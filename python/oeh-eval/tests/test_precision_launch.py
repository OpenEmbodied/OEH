"""The Precision track through launch.py (experiments/precision/handoff.md): the L0P spec is the gen72 reference spec with
the ladder's L0 changes plus the Precision panel and the H100 pool, its review block adds nothing, and the per-task dev /
hold-out case files name real panel cases on the user's layout split (dev l0+l1, hold-out l2+l3)."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
OPS = PACKAGE / "ops/campaigns/review-ladder"
REFERENCE = PACKAGE / "examples/matrix/robodojo-r2-generalization-5090.yaml"
PANEL = PACKAGE / "examples/task-panel-robodojo-precision.json"
TASKS = ["fasten_screws", "plug_in_charger", "insert_tubes", "pour_balls_into_vase", "play_Xylophone", "deposit_coin",
         "insert_key", "build_tower"]


def make_spec(level: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "spec.yaml"
        subprocess.run([sys.executable, str(OPS / "make_spec.py"), "--reference", str(REFERENCE), "--level", level,
                        "--suffix=-r1", "--accounts", "codex-accounts-precision.txt", "--out", str(out)],
                       check=True, capture_output=True, text=True)
        return yaml.safe_load(out.read_text())


def lines(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


class PrecisionSpecTest(unittest.TestCase):
    def test_l0p_is_l0_plus_panel_and_pool(self):
        ref = yaml.safe_load(REFERENCE.read_text())
        l0, l0p = make_spec("L0"), make_spec("L0P")
        self.assertEqual(l0p["panel"], "${oeh}/python/oeh-eval/examples/task-panel-robodojo-precision.json")
        self.assertEqual(l0["panel"], ref["panel"])  # the Generalization levels keep their panel
        self.assertEqual(l0p["roots"]["oeh"], "/root/wrs/ladder/oeh-L0P")
        self.assertEqual(l0p["defaults"]["compute"]["serving"]["service_pool"], "h100")
        self.assertEqual(l0p["defaults"]["compute"]["driver_version"], "any")
        # the review block: the reference's, key for key, apart from the teacher's accounts file (no rescue, no truth)
        expected = json.loads(json.dumps(ref["review"]))
        expected["teacher"]["codex_accounts_file"] = "${campaign}/codex-accounts-precision.txt"
        self.assertEqual(l0p["review"], expected)
        self.assertEqual(l0p["review"], l0["review"])
        for key in ("sim_truth", "takeover_program", "rescue_skills", "rescue_cell", "judgement"):
            self.assertNotIn(key, l0p["review"])
        # everything else equals L0 once the level's own names, panel and pool are set aside
        for spec in (l0, l0p):
            for k in ("campaign_id", "roots", "state", "panel"):
                spec.pop(k)
            spec["defaults"]["compute"].pop("serving")
            for k in ("policy_gpu_model", "driver_version"):
                spec["defaults"]["compute"].pop(k, None)
        self.assertEqual(l0p, l0)


    def test_l0pf_is_l0p_on_the_fasten_tree_with_the_200s_timeout(self):
        # exp/precision-fasten: the same Review as L0P (no rescue, no truth, no takeover), on the line's own checkout, with
        # the card manager's 2026-11-03 timing: request_timeout_s 150 -> 200 and turn_seconds 1800 -> 1870 (the least
        # validate_review accepts: 900 + 4 x 200 + 50 + 120).
        l0p, l0pf = make_spec("L0P"), make_spec("L0PF")
        self.assertEqual(l0pf["roots"]["oeh"], "/root/wrs/ladder/oeh-L0PF")
        self.assertEqual(l0pf["panel"], l0p["panel"])
        self.assertEqual(l0pf["defaults"]["compute"], l0p["defaults"]["compute"])
        self.assertEqual(l0pf["review"]["teacher"]["request_timeout_s"], 200)
        self.assertEqual(l0pf["review"]["turn_seconds"], 1870)
        self.assertEqual(l0p["review"]["teacher"]["request_timeout_s"], 150)  # L0P itself is untouched
        self.assertEqual(l0p["review"]["turn_seconds"], 1800)
        expected = json.loads(json.dumps(l0p["review"]))
        expected["teacher"]["request_timeout_s"] = 200
        expected["turn_seconds"] = 1870
        self.assertEqual(l0pf["review"], expected)
        for key in ("sim_truth", "takeover_program", "rescue_skills", "rescue_cell", "judgement"):
            self.assertNotIn(key, l0pf["review"])
        for spec in (l0p, l0pf):
            for k in ("campaign_id", "roots", "state", "review"):
                spec.pop(k)
        self.assertEqual(l0pf, l0p)

    def test_l0wxpf_is_wallx_alone_on_the_precision_panel(self):
        # user 2026-11-10: every task moves to WallX. The fasten WallX baseline = the ladder's WallX-alone level on the 5090's local
        # instance (L0WXG4Z / L0WXG5Z) with the Precision panel, on the level's own tree; nothing else differs.
        for card, port in (("4", 22400), ("5", 22500)):
            base, pf = make_spec(f"L0WXG{card}Z"), make_spec(f"L0WXPF{card}")
            self.assertEqual(pf["roots"]["oeh"], f"/root/wrs/ladder/oeh-L0WXPF{card}")  # launch.py: the tree of the level's own name
            self.assertEqual(pf["panel"], make_spec("L0P")["panel"])
            self.assertEqual(pf["benchmarks"]["robodojo"]["backend"], base["benchmarks"]["robodojo"]["backend"])
            self.assertIn(str(port), pf["benchmarks"]["robodojo"]["backend"]["url"])
            self.assertEqual(pf["conditions"], base["conditions"])
            self.assertNotIn("review", pf)  # fast mode: no teacher, no login
            for spec in (base, pf):
                for k in ("campaign_id", "roots", "state", "panel"):
                    spec.pop(k, None)
            self.assertEqual(pf, base)

    def test_l3wxpf_is_the_compliant_fasten_takeover_level_on_wallx(self):
        for card, port in (("4", 22400), ("5", 22500)):
            l3 = make_spec(f"L3WXPF{card}")
            r, t = l3["review"], l3["review"]["takeover_program"]
            self.assertEqual(l3["roots"]["oeh"], f"/root/wrs/ladder/oeh-L3WXPF{card}")
            self.assertEqual(l3["panel"], "${oeh}/python/oeh-eval/examples/task-panel-robodojo-precision.json")
            self.assertIn(str(port), l3["benchmarks"]["robodojo"]["backend"]["url"])
            self.assertEqual(l3["benchmarks"]["robodojo"]["backend"], make_spec(f"L3WXG{card}Z")["benchmarks"]["robodojo"]["backend"])
            self.assertTrue(t["advisory"] and t["observed_only"])
            self.assertEqual(t["lock_mode"], "advise")
            self.assertEqual(t["triggers"], {"truth": [], "start": False, "model": True})
            self.assertFalse(t.get("hold_after_lock", False) or t.get("hold_after_program", False))
            self.assertNotIn("sim_truth", r)
            self.assertIs(r["rescue_skills"]["truth_in_cell"], False)
            self.assertEqual(r["rescue_skills"]["primitives"], ["locate", "fasten_all_obs", "nut_pick_obs", "nut_move_obs", "nut_seat_obs"])
            self.assertEqual(r["rescue_skills"]["locate"], {"provider": "perception", "socket": "/root/wrs/ladder/locate-pf2/service.sock", "prime_label": "parts"})
            self.assertEqual((t["budget_steps"], t["max_cell_rows"], r["rescue_cell_rows"]), (1900, 1900, 1900))
            for key, recipe in t["recipes"].items():
                self.assertLessEqual(len(key), 64)
                self.assertLessEqual(len(recipe["text"]), 4000)
                self.assertIs(recipe["start"], False)
            self.assertEqual((r["teacher"]["request_timeout_s"], r["turn_seconds"]), (200, 1870))

    def test_l3pf_is_the_compliant_fasten_takeover_level(self):
        # fasten_screws round 1 (S4): L2's Review + the takeover program (advisory, observed_only, no truth trigger, no start
        # trigger) + the fasten locate (perception, no SAM3) + nut_place_obs; evidence under the 4000-char recipe limit; L0PF timing.
        l3 = make_spec("L3PF")
        r = l3["review"]
        self.assertEqual(l3["roots"]["oeh"], "/root/wrs/ladder/oeh-L3PF")
        self.assertEqual(l3["panel"], "${oeh}/python/oeh-eval/examples/task-panel-robodojo-precision.json")
        self.assertEqual(l3["defaults"]["compute"]["serving"]["service_pool"], "h100")
        t = r["takeover_program"]
        self.assertTrue(t["advisory"] and t["observed_only"])
        self.assertEqual(t["triggers"], {"truth": [], "start": False, "model": True})
        self.assertFalse(t.get("hold_after_lock", False) or t.get("hold_after_program", False))
        self.assertNotIn("sim_truth", r)
        self.assertEqual(r["rescue_skills"]["primitives"], ["locate", "nut_place_obs"])
        self.assertEqual(r["rescue_skills"]["locate"]["provider"], "perception")
        for text in (v["text"] for v in t["recipes"].values()):
            self.assertLessEqual(len(text), 4000)
        self.assertEqual((r["teacher"]["request_timeout_s"], r["turn_seconds"]), (200, 1870))
        # round 1d (develop + PR #82 merged): the compliant-config fields the stage rule names
        self.assertEqual(t["lock_mode"], "advise")
        self.assertTrue(all(v["start"] is False for v in t["recipes"].values()))
        self.assertIs(r["rescue_skills"]["truth_in_cell"], False)

class PrecisionCasesTest(unittest.TestCase):
    # The other Precision tasks' case files and the track's Dev / Test sets stay on their lines' branches (this file's
    # test_case_files_split_layouts_and_name_real_panel_cases is there, on exp/precision-fasten-r1d): only fasten_screws' cases are here.
    def test_fasten_round1_dev_and_holdout_are_distinct_panel_cases(self):
        # fasten_screws round 1 (rsi-round): dev g0-g2 x l0,l1; the seeded hold-out (20261109) uses layouts the task never ran,
        # one layout file per case (RoboDojo reseeds by layout id only), never a dev case
        panel = {c["case_id"]: c for c in json.loads(PANEL.read_text())["benchmarks"]["robodojo"]["cases"]}
        dev = [l for l in lines(OPS / "cases-precision-fasten_screws.txt") if not l.startswith("#")]
        hold = [l for l in lines(OPS / "cases-holdout-precision-fasten_screws-r1.txt") if not l.startswith("#")]
        self.assertEqual((len(dev), len(hold)), (6, 6))
        self.assertFalse(set(dev) & set(hold))
        for cid in dev + hold:
            self.assertEqual((panel[cid]["task"], panel[cid]["variant"]), ("fasten_screws", "standard"))
        self.assertEqual({panel[c]["layout_id"] for c in hold} & {0, 1, 2}, set())
        self.assertEqual(len({panel[c]["layout"]["sha256"] for c in dev + hold}), 12)
        self.assertEqual({panel[c]["eval_seed"] for c in hold}, {0, 1, 2})
        # round 1d: r1 was used once (round 1c, 4/6); r2 (seed 20261111) shares no case and no layout file with dev or r1
        hold2 = [l for l in lines(OPS / "cases-holdout-precision-fasten_screws-r2.txt") if not l.startswith("#")]
        self.assertEqual(len(hold2), 6)
        self.assertFalse(set(hold2) & (set(dev) | set(hold)))
        self.assertEqual(len({panel[c]["layout"]["sha256"] for c in dev + hold + hold2}), 18)
        self.assertEqual({panel[c]["layout_id"] for c in hold2} & {0, 1, 2, 3}, set())
        self.assertEqual({panel[c]["eval_seed"] for c in hold2}, {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
