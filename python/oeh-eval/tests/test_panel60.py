"""RoboDojo panel60 is frozen from the paper's panel and checked, file by file, against the layouts a pod holds.

list_robodojo_layouts.py runs where the pinned RoboDojo assets are and records every task's layout files in the
official order; select_panel60.py turns the GPT-as-Policy panel into an OEH task panel only if each case's recorded
layout file and hash is the one the pod holds at that layout id.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from oeh_eval.panel import load_case
from oeh_eval.robodojo import official_layout_files

OPS = Path(__file__).resolve().parents[1] / "ops/panel"
SIX = ("organize_table", "classify_objects_by_language", "imitate_sorting_sequence", "classify_objects",
       "build_tower", "make_kong", "put_bottles_into_dustbin")
THREE = ("arrange_largest_number", "pack_objects_into_box", "fold_clothes")
LAYOUT_DIR = "Assets/Eval_Layout/RoboDojo/arx_x5/0"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, OPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class Panel60Test(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name)
        self.robo = self.tmp / "RoboDojo"
        runtime = {task: 6 for task in SIX} | {task: 3 for task in THREE} | {f"{task}_random": 3 for task in THREE}
        for task, count in runtime.items():
            write(self.robo / f"task/RoboDojo/tasks/{task}.py", f"class T:\n    def __init__(self):\n"
                                                              f"        self.step_lim = {700 + count}\n")
            for index in range(count + 2):  # more layout files than the panel uses, as on the pod
                write(self.robo / LAYOUT_DIR / f"{task}_{index}.json", json.dumps({"task": task, "layout": index}))
        write(self.robo / "src/eval_client/main.py", "# official\n")
        subprocess.run(["git", "init", "-q", str(self.robo)], check=True)
        subprocess.run(["git", "-C", str(self.robo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.robo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "commit", "-qm", "fixture"], check=True)
        self.head = subprocess.check_output(["git", "-C", str(self.robo), "rev-parse", "HEAD"], text=True).strip()
        self.manifest = write(self.tmp / "robodojo-asset-manifest.json", json.dumps({"revision": "a" * 40}))
        cases = []
        for task in SIX + THREE:
            variants = [("standard", task, index) for index in range(6 if task in SIX else 3)]
            if task in THREE:
                variants += [("random", f"{task}_random", index) for index in range(3)]
            for variant, runtime_task, index in variants:
                path = f"{LAYOUT_DIR}/{runtime_task}_{index}.json"
                cases.append({"case_id": f"{task}__{variant}__g0__l{index}", "task": task,
                              "runtime_task": runtime_task, "variant": variant, "replica_id": 0,
                              "rollout_index": index, "eval_seed": 0, "layout_id": index, "reset_seed": index,
                              "simulator_initial_seed": 0, "policy_rng_seed": 0,
                              "layout": {"path": path, "sha256": hashlib.sha256((self.robo / path).read_bytes())
                                         .hexdigest()}, "native_support_trajectories": []})
        self.panel60 = {"schema": "hybrid_rollout.robodojo.evaluation_panel.v1", "panel_id": "robodojo_panel60_v1",
                        "native_source_commit": "ee67a1468510da7624a089164402359f2afc72c8",
                        "invalid_layout_policy": "Record and exclude native-invalid cases; no automatic replacement "
                                                 "or retry", "pairing": "Reuse this manifest unchanged across methods",
                        "panel_sha256": "9641fa252856c5ffc07b269c9fef4fed7f5bbc91b45ea0e93fe2a39fa73944b7",
                        "cases": cases}
        self.select = load_script("select_panel60")
        self.select.PINS = {"robodojo": self.head, "robodojo_assets": "a" * 40}  # the fixture stands in for the pins
        self.select.SOURCE = dict(self.select.SOURCE, native_source_commit=self.head)
        self.panel60["native_source_commit"] = self.head

    def tearDown(self):
        self.temp.cleanup()

    def listing(self) -> Path:
        out = self.tmp / "listing.json"
        tasks = sorted({case["runtime_task"] for case in self.panel60["cases"]})
        subprocess.run([sys.executable, str(OPS / "list_robodojo_layouts.py"), "--root", str(self.robo),
                        "--asset-manifest", str(self.manifest), "--tasks", *tasks, "--out", str(out)],
                       check=True, capture_output=True, text=True)
        return out

    def build(self, listing: Path) -> dict:
        panel60 = self.tmp / "panel60.json"
        panel60.write_text(json.dumps(self.panel60), encoding="utf-8")
        self.select.SOURCE = dict(self.select.SOURCE, file_sha256=self.select.sha(panel60))
        return self.select.build(self.panel60, self.select.sha(panel60),
                                 json.loads(listing.read_text(encoding="utf-8")), listing)

    def test_the_panel_holds_every_case_verified_and_loads_with_its_layout_ids(self):
        listing = self.listing()
        data = json.loads(listing.read_text(encoding="utf-8"))
        self.assertEqual(data["robodojo_head"], self.head)
        self.assertEqual([name for name, _ in data["layouts_g0"]["fold_clothes"]],
                         [f"fold_clothes_{index}.json" for index in range(5)])  # the random files are another task
        panel = self.build(listing)
        entry = panel["benchmarks"]["robodojo"]
        self.assertEqual(list(panel["benchmarks"]), ["robodojo"])  # one benchmark (PANEL4)
        self.assertEqual((len(entry["cases"]), len(entry["tasks"])), (60, 13))
        self.assertEqual([case["case_id"] for case in entry["cases"] if case["role"] == "pilot"],
                         ["classify_objects__standard__g0__l0", "build_tower__standard__g0__l3",
                          "fold_clothes__random__g0__l1"])
        self.assertEqual(entry["layout_sets"]["fold_clothes_random"]["count"], 5)
        path = write(self.tmp / "task-panel-robodojo-panel60.json", json.dumps(panel))
        reference = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "case_id": "fold_clothes__random__g0__l1"}
        case = load_case(reference, "robodojo")
        self.assertTrue(case.complete)
        files = official_layout_files(self.robo, "arx_x5", 0, case.case["runtime_task"])
        self.assertEqual(files[case.case["layout_id"]].name, "fold_clothes_random_1.json")

    def test_a_layout_the_pod_holds_differently_stops_the_freeze(self):
        (self.robo / LAYOUT_DIR / "build_tower_3.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "build_tower__standard__g0__l3: panel60 records"):
            self.build(self.listing())

    def test_only_the_pinned_panel60_is_accepted(self):
        listing = self.listing()
        panel60 = self.tmp / "panel60.json"
        panel60.write_text(json.dumps(self.panel60), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not the pinned robodojo_panel60_v1"):
            self.select.build(self.panel60, "0" * 64, json.loads(listing.read_text(encoding="utf-8")), listing)

    @unittest.skipUnless(os.environ.get("OEH_TEST_PANEL60"), "set OEH_TEST_PANEL60 to the pinned robodojo_panel60_v1.json")
    def test_the_pinned_source_facts_match_the_real_panel60(self):
        select = load_script("select_panel60")
        path = Path(os.environ["OEH_TEST_PANEL60"])
        real = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(select.sha(path), select.SOURCE["file_sha256"])
        self.assertEqual((real["panel_id"], real["panel_sha256"], real["native_source_commit"]),
                         (select.PANEL_ID, select.SOURCE["panel_sha256"], select.PINS["robodojo"]))
        self.assertEqual(len(real["cases"]), 60)
        self.assertEqual(len({case["runtime_task"] for case in real["cases"]}), 13)
        self.assertTrue(set(select.PILOT) <= {case["case_id"] for case in real["cases"]})
        self.assertEqual({case["eval_seed"] for case in real["cases"]}, {0})



class CommittedPanel60Test(unittest.TestCase):
    """The committed panel file is exactly what the builder makes from the committed listing (pod d24tuddy2218c0,
    RoboDojo ee67a14, assets 91f76c2, 2026-09-28): every case's layout file and hash, the step limits, the pins."""

    def test_the_committed_panel_matches_its_listing_and_loads(self):
        examples = OPS.parents[1] / "examples"
        panel_path = examples / "task-panel-robodojo-panel60.json"
        listing_path = examples / "robodojo-layout-listing-panel60.json"
        panel, listing = (json.loads(path.read_text(encoding="utf-8")) for path in (panel_path, listing_path))
        select = load_script("select_panel60")
        self.assertEqual((listing["robodojo_head"], listing["assets_head"]),
                         (select.PINS["robodojo"], select.PINS["robodojo_assets"]))
        entry = panel["benchmarks"]["robodojo"]
        self.assertEqual(entry["selection"]["layout_listing"]["sha256"], select.sha(listing_path))
        self.assertEqual((len(entry["cases"]), len(entry["tasks"])), (60, 13))
        for case in entry["cases"]:
            name, digest = listing["layouts_g0"][case["runtime_task"]][case["layout_id"]]
            self.assertEqual((case["layout"]["path"], case["layout"]["sha256"]), (f"{LAYOUT_DIR}/{name}", digest))
            self.assertEqual(case["native_step_limit"], listing["step_lim"][case["runtime_task"]])
        loaded = load_case({"path": str(panel_path), "sha256": select.sha(panel_path),
                            "case_id": "fold_clothes__random__g0__l1"}, "robodojo")
        self.assertTrue(loaded.complete)
        source = os.environ.get("OEH_TEST_PANEL60")
        if source:  # rebuilt byte for byte from the pinned paper panel
            self.assertEqual(json.dumps(select.build(json.loads(Path(source).read_text(encoding="utf-8")),
                                                     select.sha(Path(source)), listing, listing_path), indent=2) + "\n",
                             panel_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
