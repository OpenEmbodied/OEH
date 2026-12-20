"""Result tables over synthetic campaigns sealed through the real campaign loop."""

import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval.report import campaign_report
from oeh_eval.record import sha_bytes
from oeh_eval.tables import (BENCHMARKS, DETERMINISM, ROLES, build_tables, mcnemar_exact, parity_text, read_notes,
                             render_markdown,
                             wilson, write_tables)

import fixture_campaigns as fx
from fixture_campaigns import ok, status

try:
    import matplotlib  # noqa: F401
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

ROLES = {role: condition for role, condition in fx.ROLE_IDS.items()}
NAMES = {"openwam_direct": "OpenWAM direct", "openwam_oeh_fast": "OpenWAM through OEH (fast)",
         "openwam_oeh_hybrid_codex": "OpenWAM through OEH hybrid (Codex)"}
CASE_ROLES = {condition: role for role, condition in fx.ROLE_IDS.items()}
PANEL = {
    "robodojo": [("classify_objects__l0", "pilot", "long-horizon", "classify_objects"),
                 ("arrange__l0", "real", "generalization", "arrange"),
                 ("imitate__l0", "real", "memory", "imitate"),
                 ("build_tower__l0", "real", "precision", "build_tower"),
                 ("dustbin__l0", "real", "long-horizon", "dustbin")],
    "libero": [("libero_spatial__0__i0", "pilot", "spatial", "pick_up_the_black_bowl"),
               ("libero_object__0__i0", "real", "object", "pick_up_the_alphabet_soup")],
    "libero_plus": [("libero_plus__background__4", "pilot", "Background Textures", "bowl_table_14"),
                    ("libero_plus__camera__608", "real", "Camera Viewpoints", "bowl_view_0")],
    "robotwin": [("stack_bowls_two__demo_clean__s0", "pilot", "demo_clean", "stack_bowls_two"),
                 ("place_shoe__demo_randomized__s0", "real", "demo_randomized", "place_shoe")],
}


def build_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Four benchmarks x three conditions; every non-completed status; a missing attempt and case."""
    runs = root / "runs"
    panel = root / "task-panel.json"
    panel.write_text(json.dumps({"schema": "oeh.eval.task_panel.v1", "benchmarks": {
        name: {"status": "frozen", "cases": [
            {"case_id": case, "role": role, "domain": domain,
             ("runtime_task" if name == "robodojo" else "task_name"): task}
            for case, role, domain, task in cases]} for name, cases in PANEL.items()}}))
    robodojo = dict(runtime_reports=True, match_on=fx.STATE_MATCH)
    fx.build_case(runs, "robodojo", "classify_objects", {
        "direct": ok(True, score=1.0, frame="render-1"), "oeh_fast": ok(True, score=1.0),
        "oeh_hybrid": ok(False, score=0.4, escalations={"gate_rejection": 1, "periodic_review": 2}, codex_calls=3,
                         diverge_at=2)},
        panel_case="classify_objects__l0", **robodojo)
    fx.build_case(runs, "robodojo", "arrange", {
        "direct": ok(False, score=0.2), "oeh_fast": ok(True, score=0.9, replan_steps=8),
        "oeh_hybrid": ok(True, score=1.0, escalations={"stall_no_motion": 1, "periodic_review": 1},
                         denied={"periodic_review": 1}, codex_calls=2)},
        panel_case="arrange__l0", **robodojo)
    fx.build_case(runs, "robodojo", "imitate", {
        "direct": status("preflight_failed"), "oeh_fast": status("aborted"),
        "oeh_hybrid": status("unjudged", codex_calls=1)}, panel_case="imitate__l0", **robodojo)
    fx.build_case(runs, "robodojo", "build_tower", {
        "direct": ok(True, score=1.0), "oeh_fast": status("invalid_evidence", drop_observation=True, score=1.0),
        "oeh_hybrid": ok(True)}, panel_case="build_tower__l0", stop_after=2, **robodojo)
    for name, outcomes in (("libero", [
            {"direct": ok(False), "oeh_fast": ok(True),
             "oeh_hybrid": ok(True, escalations={"periodic_review": 1}, codex_calls=1)},
            {"direct": ok(False), "oeh_fast": ok(True),
             "oeh_hybrid": ok(False, escalations={"gate_rejection": 2}, codex_calls=2, codex_usage=1, codex_timing=1,
                              diverge_at=1)}]),
            ("libero_plus", [
                {"direct": ok(True), "oeh_fast": ok(True), "oeh_hybrid": ok(True, codex_calls=1)},
                {"direct": ok(False), "oeh_fast": ok(True), "oeh_hybrid": status("preflight_failed")}])):
        for (case, role, domain, task), outcome in zip(PANEL[name], outcomes):
            fx.build_case(runs, name, task, outcome, case_json={
                "case_id": case, "case_role": role, "domain": domain, "task": task,
                "condition_roles": CASE_ROLES})
    fx.build_case(runs, "robotwin", "stack_bowls_two", {
        "direct": ok(False, steps=40), "oeh_fast": ok(True, steps=40, diverge_at=32),
        "oeh_hybrid": status("preflight_failed")})
    fx.build_case(runs, "robotwin", "place_shoe", {
        "direct": ok(False), "oeh_fast": ok(False), "oeh_hybrid": status("preflight_failed")})
    lock = root / "matrix.lock.json"
    lock.write_text(json.dumps({"schema": "oeh.eval.matrix_lock.v1", "panel": {"path": str(panel)}, "cases": [
        {"benchmark": name, "case_id": case, "case_role": role, "domain": domain, "task": task, "seeds": [0],
         "condition_roles": CASE_ROLES, "display_names": NAMES}
        for name, cases in PANEL.items() for case, role, domain, task in cases]}))
    return runs, panel, lock


class StatisticsTest(unittest.TestCase):
    def test_wilson_interval_reference_values(self):
        self.assertIsNone(wilson(0, 0))
        low, high = wilson(0, 6)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.390334, places=5)
        low, high = wilson(3, 6)
        self.assertAlmostEqual(low, 0.187616, places=5)  # (2np + z² − z√(z² + 4np(1−p))) / 2(n + z²)
        self.assertAlmostEqual(high, 0.812384, places=5)
        low, high = wilson(6, 6)
        self.assertAlmostEqual(low, 0.609666, places=5)
        self.assertEqual(high, 1.0)
        with self.assertRaises(ValueError):
            wilson(7, 6)

    def test_exact_mcnemar_reference_values(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(1, 1), 1.0)
        self.assertEqual(mcnemar_exact(0, 5), 0.0625)
        self.assertEqual(mcnemar_exact(5, 0), 0.0625)
        self.assertEqual(mcnemar_exact(1, 6), 0.125)
        self.assertAlmostEqual(mcnemar_exact(2, 8), 0.109375)
        self.assertAlmostEqual(mcnemar_exact(0, 10), 2 / 1024)


class TablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.runs, cls.panel, cls.lock = build_fixture(cls.root)
        cls.tables = build_tables([cls.runs], lock=cls.lock, panel=cls.panel)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_a_preview_reads_the_same_records_without_rehashing_them_and_says_so(self):
        preview = build_tables([self.runs], lock=self.lock, panel=self.panel, validate=False, workers=1)
        self.assertEqual(json.dumps(preview["benchmarks"], sort_keys=True),
                         json.dumps(self.tables["benchmarks"], sort_keys=True))
        self.assertEqual((preview["validated"], self.tables["validated"]), (False, True))
        self.assertTrue(preview["notes"][0].startswith("PREVIEW, not the final tables"))
        self.assertIn("> Note: PREVIEW, not the final tables", render_markdown(preview))
        self.assertFalse(any(note.startswith("PREVIEW") for note in self.tables["notes"]))
        copy = self.root / "tampered-runs"
        shutil.copytree(self.runs, copy)
        seal_path = next(path for path in sorted(copy.rglob("attempts/*/seal.json"))
                         if json.loads(path.read_text())["attachments"])
        attachment = next(iter(json.loads(seal_path.read_text())["attachments"].values()))
        target = seal_path.parent / attachment["path"]
        target.write_bytes(target.read_bytes() + b" tampered")
        with self.assertRaisesRegex(ValueError, "attachment changed"):
            build_tables([copy], lock=self.lock, panel=self.panel)
        build_tables([copy], lock=self.lock, panel=self.panel, validate=False)  # a preview re-hashes nothing
        with self.assertRaisesRegex(ValueError, "never written"):
            campaign_report(seal_path.parent.parent.parent, write=True, validate=False)

    def test_campaign_notes_come_first_after_a_preview_note(self):
        path = self.root / "notes.md"
        path.write_text("# a comment\n\nFirst note\ncontinues here.\n\n\nSecond note.\n", encoding="utf-8")
        self.assertEqual(read_notes(path), ["First note continues here.", "Second note."])
        noted = build_tables([self.runs], lock=self.lock, panel=self.panel, notes=read_notes(path))
        self.assertTrue(noted["notes"][0].startswith("INTERIM"))  # the fixture has missing and infrastructure attempts
        self.assertEqual(noted["notes"][1:3], ["First note continues here.", "Second note."])
        self.assertIn("> Note: First note continues here.", render_markdown(noted))
        preview = build_tables([self.runs], lock=self.lock, panel=self.panel, validate=False, notes=["x"])
        self.assertTrue(preview["notes"][0].startswith("PREVIEW"))
        self.assertTrue(preview["notes"][1].startswith("INTERIM"))
        self.assertEqual(preview["notes"][2], "x")
        shipped = read_notes(Path(__file__).resolve().parents[1] / "ops/campaigns/oeh-v1-final/table-notes.md")
        self.assertEqual(len(shipped), 3)
        self.assertTrue(any("L13" in note for note in shipped))

    def test_parallel_loading_gives_the_same_tables(self):
        serial = build_tables([self.runs], lock=self.lock, panel=self.panel, workers=1)
        self.assertEqual(json.dumps(serial["benchmarks"], sort_keys=True),
                         json.dumps(self.tables["benchmarks"], sort_keys=True))
        self.assertEqual(serial["sources"]["campaigns"], self.tables["sources"]["campaigns"])

    def test_locks_split_per_compute_host_combine_into_the_same_tables(self):
        data = json.loads(Path(self.lock).read_text())
        parts = []
        for index, benchmarks in enumerate((("robodojo",), ("libero", "libero_plus", "robotwin"))):
            part = dict(data, cases=[case for case in data["cases"] if case["benchmark"] in benchmarks])
            path = self.root / f"split-{index}.lock.json"
            path.write_text(json.dumps(part))
            parts.append(path)
        split = build_tables([self.runs], lock=parts, panel=self.panel)
        self.assertEqual(json.dumps(split["benchmarks"], sort_keys=True),
                         json.dumps(self.tables["benchmarks"], sort_keys=True))
        self.assertIsNone(split["sources"]["lock"])
        self.assertEqual([item["path"] for item in split["sources"]["locks"]], [str(p.resolve()) for p in parts])
        with self.assertRaisesRegex(ValueError, "planned in two matrix locks"):
            build_tables([self.runs], lock=[self.lock, parts[0]], panel=self.panel)

    def cell(self, benchmark, case_id, role):
        row = next(r for r in self.tables["benchmarks"][benchmark]["cases"] if r["case_id"] == case_id)
        return row["cells"][role]

    def test_every_planned_attempt_is_a_row_cell_with_its_status(self):
        robodojo = self.tables["benchmarks"]["robodojo"]
        self.assertEqual([row["case_id"] for row in robodojo["cases"]],
                         ["classify_objects__l0", "arrange__l0", "imitate__l0", "build_tower__l0", "dustbin__l0"])
        self.assertEqual(self.cell("robodojo", "imitate__l0", "direct")["status"], "preflight_failed")
        self.assertEqual(self.cell("robodojo", "imitate__l0", "oeh_fast")["status"], "aborted")
        self.assertEqual(self.cell("robodojo", "imitate__l0", "oeh_hybrid")["status"], "unjudged")
        invalid = self.cell("robodojo", "build_tower__l0", "oeh_fast")
        self.assertEqual((invalid["status"], invalid["native_success"], invalid["counts_as_success"]),
                         ("invalid_evidence", True, False))
        missing = self.cell("robodojo", "build_tower__l0", "oeh_hybrid")
        self.assertEqual((missing["status"], missing["status_reason"]), ("missing", "no attempt recorded"))
        never_run = next(r for r in robodojo["cases"] if r["case_id"] == "dustbin__l0")
        self.assertEqual({never_run["cells"][role]["status"] for role in robodojo["roles_active"]}, {"missing"})
        self.assertEqual(never_run["meta_source"], "matrix lock")
        pilot = self.cell("robodojo", "classify_objects__l0", "oeh_hybrid")
        self.assertEqual((pilot["outcome"], pilot["score"], pilot["native_steps"], pilot["wall_seconds"]),
                         ("failure", 0.4, 3, 10.0))
        self.assertEqual(pilot["escalations"], {"gate_rejection": 1, "periodic_review": 2})
        self.assertEqual((pilot["codex_calls"], pilot["codex_tokens"]), (3, 3000))
        self.assertEqual(self.cell("robodojo", "classify_objects__l0", "direct")["native_steps_source"],
                         "native_step_completed events")

    def test_case_metadata_from_attempt_reset_case_json_and_panel(self):
        sources = {row["benchmark"]: row["meta_source"] for table in self.tables["benchmarks"].values()
                   for row in table["cases"] if row["campaign"]}
        self.assertEqual(sources, {"robodojo": "attempt reset", "libero": "case.json",
                                   "libero_plus": "case.json", "robotwin": "task panel"})
        robotwin = self.tables["benchmarks"]["robotwin"]["cases"]
        self.assertEqual([(r["case_id"], r["domain"], r["case_role"]) for r in robotwin],
                         [("stack_bowls_two__demo_clean__s0", "demo_clean", "pilot"),
                          ("place_shoe__demo_randomized__s0", "demo_randomized", "real")])
        self.assertEqual(self.tables["benchmarks"]["robodojo"]["conditions"]["oeh_hybrid"]["display_names"],
                         ["OpenWAM through OEH hybrid (Codex)"])

    def test_two_denominators_and_wilson_intervals(self):
        agg = self.tables["benchmarks"]["robodojo"]["aggregates"]
        direct, fast, hybrid = agg["direct"], agg["oeh_fast"], agg["oeh_hybrid"]
        self.assertEqual((direct["planned"], direct["judged"], direct["successes"]), (5, 3, 2))
        self.assertEqual((fast["planned"], fast["judged"], fast["successes"]), (5, 2, 2))
        self.assertEqual((hybrid["planned"], hybrid["judged"], hybrid["successes"]), (5, 2, 1))
        self.assertAlmostEqual(direct["rate_judged"], 2 / 3)
        self.assertAlmostEqual(direct["rate_planned"], 2 / 5)
        self.assertEqual(tuple(direct["ci_judged"]), wilson(2, 3))
        self.assertEqual(tuple(direct["ci_planned"]), wilson(2, 5))
        self.assertEqual(direct["status_counts"], {"completed": 3, "preflight_failed": 1, "aborted": 0,
                                                   "unjudged": 0, "invalid_evidence": 0, "missing": 1})
        self.assertEqual(fast["status_counts"], {"completed": 2, "preflight_failed": 0, "aborted": 1,
                                                 "unjudged": 0, "invalid_evidence": 1, "missing": 1})
        self.assertEqual(hybrid["status_counts"]["unjudged"], 1)
        self.assertEqual(hybrid["status_counts"]["missing"], 2)
        self.assertEqual(fast["native_success_not_counted"], 1)
        self.assertAlmostEqual(direct["mean_score_judged"], (1.0 + 0.2 + 1.0) / 3)
        self.assertAlmostEqual(direct["mean_score_planned"], 2.2 / 5)
        self.assertEqual(direct["score_n"], 3)
        self.assertTrue(all(sum(a["status_counts"].values()) == a["planned"] for a in agg.values()))

    def test_paired_deltas_discordant_pairs_and_exact_p(self):
        deltas = {(d["id"], d["basis"]): d for d in self.tables["benchmarks"]["robodojo"]["deltas"]}
        # Review 2026-09-28: a pair that is not comparable, an infrastructure failure in either arm and a missing
        # attempt leave the delta for both arms; a pair that differs only in an outcome stays (build_tower).
        fast = deltas[("oeh_fast-direct", "planned")]
        self.assertEqual((fast["pairs"], fast["a_only"], fast["b_only"], fast["delta"], fast["p_exact"]),
                         (2, 1, 0, -0.5, 1.0))
        self.assertEqual({(item["case_id"], item["reason"]) for item in fast["excluded"]},
                         {("arrange__l0", "pair runtime_config_mismatch"),
                          ("imitate__l0", "1 Direct: infrastructure failure awaiting its rerun"),
                          ("dustbin__l0", "not run yet: no sealed attempt for 1 Direct or 2 OEH fast")})
        hybrid_direct = deltas[("oeh_hybrid-direct", "planned")]
        self.assertEqual((hybrid_direct["a_only"], hybrid_direct["b_only"], hybrid_direct["delta"]), (1, 1, 0.0))
        self.assertEqual(hybrid_direct["unchecked_pairs"], 2)  # the fixture declares no 1↔3 comparison
        judged = deltas[("oeh_fast-direct", "judged")]
        self.assertEqual((judged["pairs"], judged["a_only"], judged["b_only"], judged["delta"]), (1, 0, 0, 0.0))
        libero = {(d["id"], d["basis"]): d for d in self.tables["benchmarks"]["libero"]["deltas"]}
        self.assertEqual((libero[("oeh_fast-direct", "planned")]["b_only"],
                          libero[("oeh_fast-direct", "planned")]["p_exact"]), (2, 0.5))
        pooled = next(item for item in self.tables["summary"] if item["benchmark"] == "pooled")
        pooled_fast = next(d for d in pooled["deltas"] if d["id"] == "oeh_fast-direct" and d["basis"] == "planned")
        self.assertEqual((pooled_fast["pairs"], pooled_fast["a_only"], pooled_fast["b_only"]), (8, 1, 4))
        self.assertAlmostEqual(pooled_fast["delta"], 3 / 8)
        self.assertEqual(pooled_fast["p_exact"], mcnemar_exact(1, 4))
        self.assertEqual(pooled_fast["p_exact"], 0.375)
        self.assertEqual((self.tables["interim"], self.tables["pending"]), (True, {"missing": 4, "infrastructure": 4}))
        common = self.tables["benchmarks"]["robodojo"]["common"]["planned"]
        self.assertEqual((common["cases"], common["rates"]["direct"]["successes"]), (2, 1))

    def test_per_domain_breakdown(self):
        domains = {d["domain"]: d for d in self.tables["benchmarks"]["robodojo"]["domains"]}
        self.assertEqual(domains["long-horizon"]["cases"], 2)
        self.assertEqual((domains["long-horizon"]["direct"]["successes"], domains["long-horizon"]["direct"]["judged"],
                          domains["long-horizon"]["direct"]["planned"]), (1, 1, 2))
        self.assertEqual(domains["memory"]["oeh_hybrid"]["judged"], 0)

    def test_parity_diagnostics_from_report_pairs(self):
        parity = {row["case_id"]: row["parity"] for row in self.tables["benchmarks"]["robodojo"]["cases"]}
        self.assertEqual(parity["classify_objects__l0"]["status"], "matched")
        self.assertEqual(parity["classify_objects__l0"]["runtime_config"], "compared")
        self.assertEqual(parity["classify_objects__l0"]["max_abs_action_delta"], 0.0)
        self.assertTrue(parity["classify_objects__l0"]["within_tolerance"])
        self.assertEqual(parity["arrange__l0"]["status"], "runtime_config_mismatch")
        self.assertEqual([m["field"] for m in parity["arrange__l0"]["mismatches"]], ["openwam.replan_steps"])
        self.assertEqual(parity["imitate__l0"]["status"], "invalid_native_attempt")
        self.assertEqual(parity["build_tower__l0"]["status"], "invalid_evidence")
        self.assertIsNone(parity["dustbin__l0"])
        robotwin = self.tables["benchmarks"]["robotwin"]["cases"][0]["parity"]
        self.assertEqual((robotwin["status"], robotwin["runtime_config"]),
                         ("matched", "not reported by left and right"))

    def test_matched_pairs_say_whether_images_differed_and_where_actions_diverged(self):
        rows = {row["case_id"]: row for table in self.tables["benchmarks"].values() for row in table["cases"]}
        classify = rows["classify_objects__l0"]  # RoboDojo: matched on the state, the direct render differs
        self.assertEqual((classify["parity"]["initial_observation_identical"], classify["parity"]["exact"],
                          classify["parity"]["first_divergence"]), (False, True, None))
        self.assertEqual(parity_text(classify["parity"]), "matched; initial images differ; actions identical")
        self.assertEqual((classify["parity_2_3"]["comparison_id"], classify["parity_2_3"]["left"],
                          classify["parity_2_3"]["right"]), ("oeh_fast_vs_hybrid", "oeh_fast", "oeh_hybrid"))
        self.assertEqual((classify["parity_2_3"]["initial_observation_identical"],
                          classify["parity_2_3"]["first_divergence"]), (True, 2))
        self.assertEqual(parity_text(classify["parity_2_3"]),
                         "matched; actions diverge at proposal 2; max|Δa| 0.5 > tol")
        robotwin = rows["stack_bowls_two__demo_clean__s0"]
        self.assertEqual((robotwin["parity"]["first_divergence"], robotwin["parity"]["action_counts"]), (32, [40, 40]))
        self.assertEqual(parity_text(robotwin["parity"]), "matched; actions diverge at proposal 32; max|Δa| 0.5 > tol;"
                                                          " runtime config not reported by left and right")
        self.assertEqual(parity_text(robotwin["parity_2_3"]), "invalid_native_attempt")  # hybrid preflight_failed
        self.assertTrue(parity_text(rows["libero_spatial__0__i0"]["parity"]).startswith("matched; actions identical"))
        self.assertEqual((rows["dustbin__l0"]["parity"], rows["dustbin__l0"]["parity_2_3"]), (None, None))

    def test_both_pairs_are_columns_of_every_case_row(self):
        markdown = render_markdown(self.tables)
        self.assertIn("| Parity 1↔2 | Parity 2↔3 |", markdown)
        self.assertIn("| ✓ 1.00 | ✓ 1.00 | ✗ 0.40 | matched; initial images differ; actions identical | "
                      "matched; actions diverge at proposal 2; max\\|Δa\\| 0.5 > tol |", markdown)
        self.assertIn("| dustbin__l0 | long-horizon | dustbin | missing | missing | missing | — | — |\n", markdown)

    def test_each_benchmark_states_its_determinism_under_its_table(self):
        markdown = render_markdown(self.tables)
        self.assertEqual(set(DETERMINISM), set(BENCHMARKS))
        for name, note in DETERMINISM.items():
            self.assertEqual(self.tables["benchmarks"][name]["determinism"], note)
            section = markdown.split(f"## {BENCHMARKS[name]}\n")[1]
            if not self.tables["benchmarks"][name]["cases"]:  # a benchmark these runs never reached: no table
                self.assertTrue(section.lstrip().startswith("No campaign directories were found"))
                continue
            self.assertIn(f"> Determinism: {note}",
                          section[section.index("### Outcomes"):section.index("### Episode detail")])
        self.assertIn("not reproducible", DETERMINISM["robodojo"])
        self.assertIn("index 31", DETERMINISM["robotwin"])
        self.assertIn("expert check", DETERMINISM["robotwin"])
        self.assertIn("deterministic", DETERMINISM["libero_plus"])

    def test_hybrid_escalation_summary(self):
        esc = self.tables["benchmarks"]["robodojo"]["escalation"]
        self.assertEqual(esc["episodes"], 3)
        self.assertEqual(esc["by_reason"], {"gate_rejection": 1, "periodic_review": 3, "stall_no_motion": 1})
        self.assertEqual(esc["denied_by_reason"], {"periodic_review": 1})
        self.assertEqual((esc["codex_calls_mean"], esc["codex_calls_max"], esc["codex_tokens_total"]),
                         (2.0, 3, 6000))
        # Six timed calls: 900 + 1000 + 1100 (classify), 900 + 1000 (arrange), 900 (imitate, unjudged).
        self.assertEqual((esc["codex_call_ms_total"], esc["codex_timing_unknown_episodes"]), (5800.0, 0))
        self.assertAlmostEqual(esc["codex_call_ms_mean"], 5800 / 6)
        self.assertEqual([item["codex_call_ms"] for item in esc["per_episode"]], [3000.0, 1900.0, 900.0])
        libero = self.tables["benchmarks"]["libero"]["escalation"]
        self.assertEqual((libero["codex_tokens_total"], libero["codex_usage_unknown_episodes"]), (1000, 1))
        self.assertEqual((libero["codex_call_ms_total"], libero["codex_call_ms_mean"],
                          libero["codex_timing_unknown_episodes"]), (900.0, 900.0, 1))
        self.assertEqual(self.tables["benchmarks"]["robotwin"]["escalation"]["episodes"], 0)
        self.assertIn("Codex call time (fully timed episodes) 5.8 s in total, 1.0 s per call; episodes with untimed "
                      "Codex calls: 0.", render_markdown(self.tables))

    def test_cli_writes_markdown_csv_json_and_figures(self):
        out = self.root / "tables-cli"
        process = subprocess.run([sys.executable, "-m", "oeh_eval.cli", "tables", "--campaigns", str(self.runs),
                                  "--out", str(out), "--lock", str(self.lock), "--panel", str(self.panel)],
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        markdown = (out / "tables.md").read_text()
        for text in ("## Cross-benchmark summary", "## RoboDojo", "## LIBERO", "## LIBERO-Plus", "## RoboTwin",
                     "preflight_failed", "aborted", "unjudged", "invalid_evidence (native ✓)", "missing",
                     "✓ 1.00", "✗ 0.40", "runtime_config_mismatch: openwam.replan_steps",
                     "All benchmarks (pooled)", "+38 pp (0.375, 8)", "−50 pp (1, 2)", "| 0 pp (1, 2)",
                     "1/2 = 50% [9–91%]", "Parity diagnostics", "# OEH campaign results — INTERIM",
                     "Primary basis: **planned**", "Sensitivity: the judged basis", "Left out of the comparisons",
                     "### Failure classes"):
            self.assertIn(text, markdown)
        data = json.loads((out / "tables.json").read_text())
        self.assertEqual(data["schema"], "oeh.eval.tables.v1")
        self.assertEqual(data["benchmarks"]["robodojo"]["aggregates"]["direct"]["planned"], 5)
        with (out / "robodojo.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["case_id"] for row in rows][-1], "dustbin__l0")
        self.assertEqual(rows[2]["direct_status"], "preflight_failed")
        self.assertEqual(rows[0]["oeh_hybrid_escalations"], "gate_rejection:1;periodic_review:2")
        self.assertEqual(rows[0]["oeh_hybrid_codex_call_ms"], "3000.0")
        self.assertAlmostEqual(float(rows[0].pop("parity_2_3_max_abs_action_delta")), 0.5)
        self.assertEqual({key: rows[0][key] for key in rows[0] if key.startswith("parity")}, {
            "parity_status": "matched", "parity_runtime_config": "compared", "parity_max_abs_action_delta": "0.0",
            "parity_within_tolerance": "True", "parity_exact": "True", "parity_first_divergence": "",
            "parity_initial_observation_identical": "False",
            "parity_2_3_status": "matched", "parity_2_3_runtime_config": "compared",
            "parity_2_3_within_tolerance": "False", "parity_2_3_exact": "False", "parity_2_3_first_divergence": "2",
            "parity_2_3_initial_observation_identical": "True"})
        self.assertEqual(rows[-1]["parity_2_3_status"], "")
        self.assertIn("Provenance: OEH source hashes not checked against a deploy commit", markdown)
        self.assertIsNone(data["provenance"])
        self.assertIsNone(data["sources"]["campaigns"][0]["provenance"])
        with (out / "robodojo-attempts.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 15)
        if HAVE_MATPLOTLIB:
            figures = out / "figures"
            for stem in ("robodojo-success", "robodojo-outcomes", "libero-success", "libero_plus-outcomes",
                         "robotwin-success", "summary-success", "hybrid-escalations"):
                for suffix in (".png", ".svg"):
                    self.assertGreater((figures / (stem + suffix)).stat().st_size, 1000, stem + suffix)
            self.assertIn("![summary-success](figures/summary-success.png)", markdown)
        else:
            self.assertIn("figures skipped", process.stderr)

    def test_tables_render_without_matplotlib(self):
        with patch("oeh_eval.figures._pyplot", return_value=None):
            result = write_tables(json.loads(json.dumps(self.tables)), self.root / "no-figures")
        self.assertIn("matplotlib is not installed", result["figures"]["skipped"])
        markdown = (self.root / "no-figures/tables.md").read_text()
        self.assertIn("Figures skipped: matplotlib is not installed", markdown)
        self.assertTrue((self.root / "no-figures/robotwin.csv").is_file())
        self.assertFalse((self.root / "no-figures/figures").exists())

    def test_a_failing_figure_costs_no_table(self):
        """tables.json is written before the figures; a figure that raises is recorded as skipped (T2-6: an unknown
        role's colour once crashed a review campaign's tables)."""
        with patch("oeh_eval.figures.render_figures", side_effect=KeyError("oeh_review")):
            result = write_tables(json.loads(json.dumps(self.tables)), self.root / "figure-fails")
        self.assertIn("rendering failed: KeyError", result["figures"]["skipped"])
        data = json.loads((self.root / "figure-fails/tables.json").read_text())
        self.assertIn("rendering failed", data["figures"]["skipped"])
        self.assertIn("Figures skipped: rendering failed", (self.root / "figure-fails/tables.md").read_text())

    def test_every_role_has_a_colour_and_an_unknown_one_falls_back(self):
        from oeh_eval.figures import CONDITION_COLORS, MUTED, condition_color
        self.assertTrue(set(ROLES) <= set(CONDITION_COLORS))
        self.assertEqual(len(set(CONDITION_COLORS.values())), len(CONDITION_COLORS))
        self.assertEqual(condition_color("oeh_something_new"), MUTED)

    def test_two_directories_for_one_case_are_refused(self):
        copy = self.root / "duplicate-runs"
        shutil.copytree(self.runs / "libero", copy / "libero")
        with self.assertRaisesRegex(ValueError, "two campaign directories hold libero case"):
            build_tables([self.runs, copy], panel=self.panel)


class MarkdownEscapingTest(unittest.TestCase):
    def test_names_and_reasons_cannot_break_a_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fx.build_case(root / "runs", "robotwin", "stack|bowls", {
                "direct": ok(True), "oeh_fast": ok(False),
                "oeh_hybrid": ok(True, escalations={"stall|gripper\nflip": 2, "cost $5": 1}, codex_calls=1)},
                display_names={"oeh_hybrid": "OpenWAM | hybrid $x$\nsecond line"},
                case_json={"case_id": "case|1", "case_role": "pilot", "domain": "demo|clean", "task": "stack|bowls",
                           "condition_roles": {condition: role for role, condition in fx.ROLE_IDS.items()}})
            result = write_tables(build_tables([root / "runs"]), root / "out")
            markdown = (root / "out/tables.md").read_text()
        self.assertIn("| stall\\|gripper flip | 2 | 0 |", markdown)
        self.assertIn("3 OEH hybrid: OpenWAM \\| hybrid $x$ second line", markdown)
        block: list[str] = []
        for line in markdown.splitlines() + [""]:
            if line.startswith("|"):
                block.append(line)
                continue
            if block:
                widths = {len(re.findall(r"(?<!\\)\|", row)) for row in block}
                self.assertEqual(len(widths), 1, block)
                block = []
        if HAVE_MATPLOTLIB:
            self.assertFalse(result["figures"]["skipped"])


class PlannedSeedTest(unittest.TestCase):
    def test_every_planned_seed_without_a_campaign_is_a_missing_row(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            roles = {condition: role for role, condition in fx.ROLE_IDS.items()}
            fx.build_case(root / "runs", "libero", "task_a", {role: ok(True) for role in fx.ROLE_IDS},
                          case_json={"case_id": "case_a", "case_role": "real", "domain": "d", "task": "task_a",
                                     "condition_roles": roles})
            lock = root / "lock.json"
            lock.write_text(json.dumps({"schema": "oeh.eval.matrix_lock.v1", "panel": {"path": str(root / "none")},
                                        "cases": [{"benchmark": "libero", "case_id": "case_a", "seeds": [0, 1],
                                                   "condition_roles": roles, "display_names": {}}]}))
            table = build_tables([root / "runs"], lock=lock)["benchmarks"]["libero"]
        self.assertEqual([(row["case_id"], row["seed"]) for row in table["cases"]], [("case_a", 0), ("case_a", 1)])
        self.assertEqual({table["cases"][1]["cells"][role]["status"] for role in table["roles_active"]}, {"missing"})
        self.assertEqual((table["aggregates"]["direct"]["planned"], table["aggregates"]["direct"]["successes"]), (2, 1))


class InterruptedWriteTest(unittest.TestCase):
    def test_a_campaign_resumes_past_temp_files_an_interrupted_write_left(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outcomes = {"direct": ok(True), "oeh_fast": ok(True), "oeh_hybrid": ok(False)}
            case = fx.build_case(root, "robotwin", "stack_bowls_two", outcomes, stop_after=1)
            for stale in ("campaign.json.tmp", "report.json.tmp", "report.json.tmp.tmp"):
                (case / stale).write_text("left by an interrupted writer")
            (case / "report.json").unlink()
            fx.build_case(root, "robotwin", "stack_bowls_two", outcomes)
            self.assertEqual(len(json.loads((case / "report.json").read_text())["attempts"]), 3)


class SealedSplitTest(unittest.TestCase):
    def test_sealed_outcomes_stay_closed_until_every_attempt_is_recorded(self):
        from oeh_eval.campaign import run_campaign
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fx.fake_config(root, "robotwin", "stack_bowls_two", {
                "direct": ok(True), "oeh_fast": ok(False), "oeh_hybrid": ok(True)}, split="sealed")
            output, seen = root / "sealed", []
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                partial = run_campaign(config, output, on_attempt=seen.append, should_stop=lambda: bool(seen))
                subset = run_campaign(config, output, conditions=[fx.ROLE_IDS["oeh_fast"]])
                for view in (seen[0], partial, subset):
                    self.assertIn("withheld", view)
                    self.assertFalse(any("native" in row for row in view["attempts"]))
                self.assertEqual([row["status"] for row in subset["attempts"]], ["completed", "completed"])
                self.assertFalse((output / "report.json").exists())
                complete = run_campaign(config, output, conditions=[fx.ROLE_IDS["oeh_hybrid"]])
            self.assertTrue(complete["all_attempts_recorded"])
            self.assertEqual(sorted((row["condition"], row["native"]["success"]) for row in complete["attempts"]),
                             sorted((fx.ROLE_IDS[role], value) for role, value in
                                    (("direct", True), ("oeh_fast", False), ("oeh_hybrid", True))))
            self.assertTrue((output / "report.json").is_file())


class SealedTablesTest(unittest.TestCase):
    def test_incomplete_sealed_campaign_stays_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = fx.build_case(root, "robotwin", "stack_bowls_two", {
                "direct": ok(True), "oeh_fast": ok(True), "oeh_hybrid": ok(False)}, split="sealed")
            self.assertEqual(len(build_tables([root])["benchmarks"]["robotwin"]["cases"]), 1)
            attempt = next((case / "attempts").iterdir())
            attempt.rename(root / "set-aside")
            with self.assertRaisesRegex(ValueError, "stays closed|results stay closed"):
                build_tables([root])


class ParityTextTest(unittest.TestCase):
    MATCHED = {"status": "matched", "runtime_config": "compared", "initial_observation_identical": False,
               "exact": False, "first_divergence": 32, "action_counts": [1120, 1120], "max_abs_action_delta": 1.05,
               "within_tolerance": False}

    def test_a_matched_pair_reads_where_its_two_runs_parted(self):
        self.assertEqual(parity_text(self.MATCHED),
                         "matched; initial images differ; actions diverge at proposal 32; max|Δa| 1.05 > tol")
        identical = dict(self.MATCHED, initial_observation_identical=True, exact=True, first_divergence=None,
                         max_abs_action_delta=0.0, within_tolerance=True)
        self.assertEqual(parity_text(identical), "matched; actions identical")
        prefix = dict(self.MATCHED, initial_observation_identical=True, first_divergence=1100,
                      action_counts=[1100, 1120], max_abs_action_delta=None)
        self.assertEqual(parity_text(prefix), "matched; actions diverge at proposal 1100; 1100 vs 1120 proposals")
        unreported = dict(identical, runtime_config="not reported by left")
        self.assertEqual(parity_text(unreported), "matched; actions identical; runtime config not reported by left")
        self.assertEqual(parity_text(unreported, runtime=False), "matched; actions identical")
        self.assertEqual(parity_text({"status": "missing_condition", "missing": ["openwam_oeh_hybrid_codex"]}),
                         "missing_condition: openwam_oeh_hybrid_codex")
        self.assertEqual(parity_text(None), "—")

    def test_a_layout_mismatch_names_the_seed_each_side_kept(self):
        self.assertEqual(parity_text({"status": "layout_mismatch", "layouts": ["100001", "100000"],
                                      "layout_derived": ["robotwin_client.instruction"]}),
                         "layout_mismatch: 100001 vs 100000 (robotwin_client.instruction follows the layout)")
        self.assertEqual(parity_text({"status": "layout_mismatch", "layouts": ["3", "4"], "layout_derived": []}),
                         "layout_mismatch: 3 vs 4")


class ModelTimingTest(unittest.TestCase):
    def test_call_time_comes_from_model_timing_rows_when_the_calls_carry_none(self):
        """The live OEH runtime times each VLA and Codex call in a `model_timing` row; the direct bridge times its
        calls on the `model_call` rows themselves."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            timed = fx.build_case(root, "libero", "timed", {
                "direct": ok(True, vla_calls=2), "oeh_fast": ok(True, vla_calls=1),
                "oeh_hybrid": ok(True, vla_calls=2, codex_calls=2)})
            untimed = fx.build_case(root, "libero", "untimed", {
                "direct": ok(True), "oeh_fast": ok(True),
                "oeh_hybrid": ok(True, vla_calls=1, codex_calls=2, codex_timing=1)})
            attempts = {(path.name, row["condition"]): row for path in (timed, untimed)
                        for row in campaign_report(path, write=False)["attempts"]}

        def times(case, role):
            row = attempts[(case, fx.ROLE_IDS[role])]
            return row["model_call_ms"], row["gpt_call_ms"]
        self.assertEqual(times("timed", "direct"), (100.0, None))  # durations on the call rows, as before
        self.assertEqual(times("timed", "oeh_fast"), (50.0, None))  # no Codex model in condition 2
        self.assertEqual(times("timed", "oeh_hybrid"), (2000.0, 1900.0))  # 2 × 50 VLA + 900 + 1000 Codex
        self.assertEqual(times("untimed", "oeh_hybrid"), (950.0, None))  # Codex req-1 has no timing row
        self.assertEqual(times("untimed", "direct"), (None, None))


class EscalationTimingTest(unittest.TestCase):
    def test_a_hybrid_episode_without_a_codex_call_has_no_usage_or_timing_to_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for task, hybrid in (("a", ok(True, codex_calls=2)), ("b", ok(True)),
                                 ("c", ok(False, codex_calls=1, codex_timing=0))):
                fx.build_case(root, "libero", task, {"direct": ok(True), "oeh_fast": ok(True), "oeh_hybrid": hybrid})
            esc = build_tables([root])["benchmarks"]["libero"]["escalation"]
        self.assertEqual([item["codex_calls"] for item in esc["per_episode"]], [2, 0, 1])
        self.assertEqual((esc["codex_call_ms_total"], esc["codex_call_ms_mean"], esc["codex_timing_unknown_episodes"]),
                         (1900.0, 950.0, 1))
        self.assertEqual((esc["codex_tokens_total"], esc["codex_usage_unknown_episodes"]), (3000, 0))


def git_commit(repo: Path, files: dict[str, str]) -> str:
    """Write ``files`` into the git repository ``repo`` (created if needed) and commit them."""
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=OEH Eval Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"], check=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


class ProvenanceTest(unittest.TestCase):
    """Every OEH source hash a campaign froze against the deploy commit's file, mapped by the path after /python/."""

    SOURCES = {"python/oeh-eval/oeh_eval/campaign.py": "# campaign\n",
               "python/oeh-policy/oeh_policy/runtime.py": "# runtime\n"}

    def test_recorded_source_hashes_equal_the_deploy_commit_or_are_named(self):
        pod = {name: "/workspace/oeh/" + name for name in self.SOURCES}  # where the pods check the repo out
        digest = {name: sha_bytes(text.encode()) for name, text in self.SOURCES.items()}
        campaign, runtime = "python/oeh-eval/oeh_eval/campaign.py", "python/oeh-policy/oeh_policy/runtime.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "oeh"
            deploy = git_commit(repo, self.SOURCES)
            later = git_commit(repo, {runtime: "# runtime, changed after the deploy\n"})
            fx.build_case(root / "runs", "robotwin", "stack_bowls_two", {role: ok(True) for role in fx.ROLE_IDS},
                          frozen_files={pod[campaign]: digest[campaign],
                                        "/workspace/oeh-campaign/RoboTwin/script/eval_policy.py": "f" * 64},
                          condition_files={"oeh_fast": {pod[runtime]: digest[runtime]},
                                           "oeh_hybrid": {pod[runtime]: digest[runtime]}})
            gone = "/workspace/oeh/python/oeh-eval/oeh_eval/gone.py"  # recorded, but not in the deploy commit
            fx.build_case(root / "runs", "libero", "task_a", {role: ok(True) for role in fx.ROLE_IDS},
                          frozen_files={pod[campaign]: digest[campaign], gone: "e" * 64})
            tables = build_tables([root / "runs"], deploy_commit=deploy[:7], repo=repo)
            self.assertEqual(tables["provenance"], {"deploy_commit": deploy, "repo": str(repo.resolve())})
            checks = {source["benchmark"]: source["provenance"] for source in tables["sources"]["campaigns"]}
            # The other checkout's script is not OEH source; runtime.py, frozen by two conditions, is one file.
            self.assertEqual(checks["robotwin"], {"checked": 2, "matched": 2, "mismatched": [],
                                                  "policy_configs_unreadable": 0})
            self.assertEqual(checks["libero"], {"checked": 2, "matched": 1, "mismatched": [gone],
                                                "policy_configs_unreadable": 0})
            statements = {name: table["provenance"]["statement"] for name, table in tables["benchmarks"].items()}
            self.assertEqual(statements["robotwin"],
                             f"all 2 recorded OEH source hashes equal deploy commit {deploy[:12]} (1 campaign)")
            self.assertEqual(statements["libero"], f"1 of 2 recorded OEH source hashes differ from deploy commit "
                                                   f"{deploy[:12]} (1 campaign): python/oeh-eval/oeh_eval/gone.py")
            self.assertEqual(statements["robodojo"],
                             f"no OEH source hash recorded to check against deploy commit {deploy[:12]} (0 campaigns)")
            changed = build_tables([root / "runs"], deploy_commit=later, repo=repo)
            robotwin = changed["benchmarks"]["robotwin"]["provenance"]
            self.assertEqual((robotwin["checked"], robotwin["matched"], robotwin["mismatched"]), (2, 1, [pod[runtime]]))
            self.assertEqual(robotwin["statement"], f"1 of 2 recorded OEH source hashes differ from deploy commit "
                                                    f"{later[:12]} (1 campaign): {runtime}")
            with self.assertRaisesRegex(ValueError, "no commit"):
                build_tables([root / "runs"], deploy_commit="0" * 40, repo=repo)
            with self.assertRaisesRegex(ValueError, "go together"):
                build_tables([root / "runs"], deploy_commit=deploy)
            out = root / "tables"
            command = [sys.executable, "-m", "oeh_eval.cli", "tables", "--campaigns", str(root / "runs"),
                       "--out", str(out), "--no-figures"]
            process = subprocess.run(command + ["--deploy-commit", deploy, "--repo", str(repo)],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            markdown = (out / "tables.md").read_text()
            data = json.loads((out / "tables.json").read_text())
            refused = subprocess.run(command + ["--deploy-commit", deploy], capture_output=True, text=True)
        section = markdown.split("## RoboTwin\n")[1]
        self.assertIn(f"Provenance: all 2 recorded OEH source hashes equal deploy commit {deploy[:12]} (1 campaign).",
                      section[:section.index("### Outcomes")])
        self.assertIn("Provenance: 1 of 2 recorded OEH source hashes differ", markdown)
        self.assertEqual(data["benchmarks"]["libero"]["provenance"]["mismatched"], [gone])
        self.assertEqual((refused.returncode, "go together" in refused.stderr), (2, True))

    def test_the_oeh_policy_sources_a_frozen_policy_config_pins_are_checked_too(self):
        """An OEH condition's oeh_policy sources are pinned in its frozen policy config, not in campaign.json."""
        from oeh_eval.tables import source_provenance
        runtime = "python/oeh-policy/oeh_policy/runtime.py"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / "oeh"
            deploy = git_commit(repo, self.SOURCES)
            by_path = root / "fast.frozen.json"  # RoboDojo, RoboTwin: identity_files by path
            by_path.write_text(json.dumps({"identity_files": {
                "/workspace/oeh/" + runtime: sha_bytes(self.SOURCES[runtime].encode()),
                "/workspace/oeh-campaign/checkpoints/OpenWAM/config.yaml": "0" * 64}}))
            by_name = root / "hybrid.frozen.json"  # LIBERO: policy_code_hashes by file name
            by_name.write_text(json.dumps({"policy_code_hashes": {"runtime.py": "d" * 64}}))
            manifest = {"frozen": {}, "condition_specs": {
                "direct": {"configuration": {}},
                "fast": {"configuration": {"policy_config": str(by_path)}},
                "hybrid": {"configuration": {"policy_config": str(by_name)}},
                "lost": {"configuration": {"policy_config": str(root / "missing.frozen.json")}}}}
            check = source_provenance(manifest, repo, deploy, {})
        self.assertEqual((check["checked"], check["matched"], check["policy_configs_unreadable"]), (2, 1, 1))
        self.assertEqual(check["mismatched"], ["/python/oeh-policy/oeh_policy/runtime.py"])


if __name__ == "__main__":
    unittest.main()
