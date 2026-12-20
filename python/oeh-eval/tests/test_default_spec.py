"""The eval/stable default spec (RoboDojo panel60, direct and OEH fast) compiles and runs a pilot case end to end.

The pod fixture holds panel60's 13 runtime tasks; the panel file is frozen from it the way it is on a pod
(list_robodojo_layouts.py, then select_panel60.py), and the default spec compiles against it with the pinned
checkouts replaced by the fixture repos.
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
from unittest.mock import patch

from oeh_eval.matrix import compile_matrix, load_spec, run_matrix
from oeh_eval.matrix_emit import CLIENT_MARGIN_SECONDS, model_call_seconds
from oeh_eval.robodojo import ADDITIONAL_INFO_LINE, LAYOUT_SELECTION_METHOD
from oeh_eval.tables import build_tables

import robodojo_official_fake as official
from robodojo_client_fixture import EVAL_ENV
from test_matrix import PINS, build_pod, write

PACKAGE = Path(__file__).resolve().parents[1]
SPEC = PACKAGE / "examples/matrix/eval-stable-robodojo-panel60.yaml"
PANEL_IN_POD = "python/oeh-eval/examples/task-panel-robodojo-panel60.json"
OPS = PACKAGE / "ops/panel"
LAYOUT_DIR = "Assets/Eval_Layout/RoboDojo/arx_x5/0"
SIX = ("organize_table", "classify_objects_by_language", "imitate_sorting_sequence", "classify_objects",
       "build_tower", "make_kong", "put_bottles_into_dustbin")
THREE = ("arrange_largest_number", "pack_objects_into_box", "fold_clothes")
STEP_LIM = 800
DIRECT, FAST = "openwam_direct", "openwam_oeh_fast"


def build_panel60_pod(tmp: Path) -> dict:
    pod = build_pod(tmp)
    robo = pod["robo"]
    write(robo / "env_cfg/arx_x5.yml", "config_name: arx_x5\ncollect_freq: 25\n")
    write(robo / "src/eval_client/eval_env.py", EVAL_ENV)
    write(robo / "env/seed_manager/seed_manager.py", "# fixture official seed manager\n")
    write(robo / "scripts/internal/run_policy_eval.sh", f"#!/bin/bash\n{ADDITIONAL_INFO_LINE}\n")
    write(robo / "scripts/robodojo.sh", official.script()).chmod(0o755)
    counts = {task: 6 for task in SIX} | {task: 3 for task in THREE} | {f"{task}_random": 3 for task in THREE}
    for task, count in counts.items():
        write(robo / f"task/RoboDojo/config/{task}.yml", f"task: {task}\n")
        write(robo / f"task/RoboDojo/tasks/{task}.py",
              f"class Task:\n    def __init__(self):\n        self.step_lim = {STEP_LIM}\n")
        extra = 3 if task.endswith("_random") else 2  # more files than the panel uses; a variant counts differently
        for index in range(count + extra):
            write(robo / LAYOUT_DIR / f"{task}_{index}.json", json.dumps({"fixture_layout": f"{task}_{index}"}))
    subprocess.run(["git", "-C", str(robo), "add", "env_cfg", "src", "env", "scripts", "task", "Assets"], check=True)
    subprocess.run(["git", "-C", str(robo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit",
                    "-qm", "panel60 fixture"], check=True)
    head = subprocess.check_output(["git", "-C", str(robo), "rev-parse", "HEAD"], text=True).strip()
    pod["heads"]["robodojo"] = head
    pod["identity"]["robodojo"]["head"] = head
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    # Freeze the panel as on a pod: listing, then the builder against a panel60 of the paper's shape.
    listing = tmp / "robodojo-layout-listing.json"
    subprocess.run([sys.executable, str(OPS / "list_robodojo_layouts.py"), "--root", str(robo), "--asset-manifest",
                    str(pod["campaign"] / "robodojo-asset-manifest.json"), "--tasks", *counts, "--out", str(listing)],
                   check=True, capture_output=True, text=True)
    cases = []
    for task in SIX + THREE:
        variants = [("standard", task, index) for index in range(6 if task in SIX else 3)]
        variants += [("random", f"{task}_random", index) for index in range(3)] if task in THREE else []
        for variant, runtime_task, index in variants:
            path = f"{LAYOUT_DIR}/{runtime_task}_{index}.json"
            cases.append({"case_id": f"{task}__{variant}__g0__l{index}", "task": task, "runtime_task": runtime_task,
                          "variant": variant, "eval_seed": 0, "layout_id": index, "reset_seed": index,
                          "layout": {"path": path, "sha256": hashlib.sha256((robo / path).read_bytes()).hexdigest()}})
    spec = importlib.util.spec_from_file_location("select_panel60", OPS / "select_panel60.py")
    select = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(select)
    panel60 = {"panel_id": "robodojo_panel60_v1", "panel_sha256": select.SOURCE["panel_sha256"],
               "native_source_commit": head, "invalid_layout_policy": "Record and exclude", "pairing": "Reuse",
               "cases": cases}
    panel60_path = write(tmp / "panel60.json", json.dumps(panel60))
    select.PINS = {"robodojo": head, "robodojo_assets": select.PINS["robodojo_assets"]}  # fixture repo for the pin
    select.SOURCE = dict(select.SOURCE, file_sha256=select.sha(panel60_path), native_source_commit=head)
    panel = select.build(panel60, select.sha(panel60_path), json.loads(listing.read_text(encoding="utf-8")), listing)
    write(pod["oeh"] / PANEL_IN_POD, json.dumps(panel, indent=2))
    text = SPEC.read_text(encoding="utf-8")
    for key, pin in pod["heads"].items():
        text = text.replace(PINS[key], pin)
    pod["spec"] = write(tmp / "eval-stable-robodojo-panel60.yaml", text)
    pod["panel"] = panel
    return pod


class DefaultSpecTest(unittest.TestCase):
    def test_the_default_spec_declares_panel60_direct_and_fast_within_the_client_timeout(self):
        spec = load_spec(SPEC)
        self.assertEqual(list(spec["benchmarks"]), ["robodojo"])
        self.assertEqual([(item["id"], item["role"]) for item in spec["conditions"]],
                         [(DIRECT, "direct"), (FAST, "oeh_fast")])
        robodojo = spec["benchmarks"]["robodojo"]
        self.assertEqual(spec["panel"], f"/workspace/oeh/{PANEL_IN_POD}")
        self.assertEqual(robodojo["layout_selection"], LAYOUT_SELECTION_METHOD)
        first, decision = robodojo["first_decision_seconds"], spec["defaults"]["decision_seconds"]
        self.assertGreaterEqual(first, decision)  # the warm-up decision is never the shortest (P0-A)
        self.assertGreaterEqual(decision, 3 * 31.3 - 5)  # ~3x oeh-v1's slowest chunk (inference + 32 rows)
        fast = model_call_seconds({"mode": "fast", "decision_seconds": decision, "first_decision_seconds": first})
        self.assertLessEqual(fast, 120 - CLIENT_MARGIN_SECONDS)  # RoboDojo's official client cuts a call at 120 s
        hybrid = model_call_seconds({"mode": "hybrid", "decision_seconds": spec["brain"]["decision_seconds"],
                                     "first_decision_seconds": first})
        self.assertGreater(hybrid, 120 - CLIENT_MARGIN_SECONDS)  # why the spec declares no oeh_hybrid condition


class DefaultSpecPodTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        self.out = self.tmp / "panel60"
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def test_pilot_cases_compile_and_the_random_variant_runs_exactly_its_layout(self):
        lock = compile_matrix(self.pod["spec"], self.out, roots=self.pod["roots"], roles=["pilot"])
        self.assertEqual({case["case_id"] for case in lock["cases"]},
                         {"classify_objects__standard__g0__l0", "build_tower__standard__g0__l3",
                          "fold_clothes__random__g0__l1"})
        layout_sets = self.pod["panel"]["benchmarks"]["robodojo"]["layout_sets"]
        self.assertEqual((layout_sets["fold_clothes"]["count"], layout_sets["fold_clothes_random"]["count"]), (5, 6))
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), [DIRECT, FAST])
            runtime_task = {"fold_clothes__random__g0__l1": "fold_clothes_random"}.get(case["case_id"], case["task"])
            self.assertEqual(case["task"], runtime_task)  # the lock runs the runtime task, the variant's own files
            self.assertEqual(data["layout_selection"], {"method": LAYOUT_SELECTION_METHOD,
                                                        "layout_count": layout_sets[runtime_task]["count"]})
            fast = json.loads(Path(case["policy_configs"]["oeh_fast"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((fast["decision_seconds"], fast["first_decision_seconds"]), (90, 90))
        case_id = "fold_clothes__random__g0__l1"
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", cases=[case_id], conditions=[DIRECT],
                                    runner_id="panel60-test"), 0)
        seal = json.loads((self.out / "robodojo" / case_id / "attempts" /
                           f"oeheval-fold_clothes_random-0-{DIRECT}" / "seal.json").read_text(encoding="utf-8"))
        self.assertEqual(seal["status"], "completed", seal.get("status_reason"))
        self.assertEqual(seal["native_outcome"]["actual_layout"], "1")
        self.assertIn("layout_selection", seal["attachments"])
        tables = build_tables([self.out / "robodojo"], lock=self.out / "matrix.lock.json")
        rows = {row["case_id"]: row for row in tables["benchmarks"]["robodojo"]["cases"]}
        self.assertEqual(set(rows), {case["case_id"] for case in lock["cases"]})  # every planned pilot case has a row
        self.assertEqual(rows[case_id]["cells"]["direct"]["status"], "completed")
        self.assertEqual(rows[case_id]["cells"]["oeh_fast"]["status"], "missing")  # planned, not yet run


if __name__ == "__main__":
    unittest.main()
