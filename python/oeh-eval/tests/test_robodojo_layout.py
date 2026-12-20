"""rdmem layout selection: one attempt runs exactly its panel layout through RoboDojo's own resume manifest."""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.install import install_direct_adapter
from oeh_eval.record import sha_file, validate_record
from oeh_eval.robodojo import (ADDITIONAL_INFO_LINE, LAYOUT_SELECTION_METHOD, RoboDojoConfig, RoboDojoJudge,
                               official_layout_files)

import robodojo_official_fake as official

HERE = Path(__file__).resolve().parent
TASK = "swap_T"
COUNT = 12                       # layout files <task>_0..11 in seed directory 0
DIRECT = "openwam_direct"


def git(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "commit", "-qm", "fixture"], check=True)


def write(path: Path, text) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.write_bytes if isinstance(text, bytes) else path.write_text)(text)
    return path


class LayoutSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        robo, xpl = self.root / "RoboDojo", self.root / "RoboDojo/XPolicyLab"
        self.robo = robo
        write(robo / "scripts/robodojo.sh", official.script()).chmod(0o755)
        write(robo / "src/eval_client/main.py", "# fixture official eval client\n")
        write(robo / "src/eval_client/eval_env.py", "# fixture official eval env\n")
        write(robo / "env/seed_manager/seed_manager.py", "# fixture official seed manager\n")
        write(robo / "scripts/internal/run_policy_eval.sh", f"#!/bin/bash\n{ADDITIONAL_INFO_LINE}\n")
        write(robo / "env_cfg/arx_x5.yml", "config_name: arx_x5\n\nobservation:\n  collect_freq: 25\n")
        layouts = robo / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
        for index in range(COUNT):  # written out of order: the official order is by the numeric suffix
            write(layouts / f"{TASK}_{(index * 5) % COUNT}.json", json.dumps({"layout": (index * 5) % COUNT}))
        write(layouts / "swap_blocks_0.json", "{}")  # another task's file is not in the list
        git(robo)
        for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "model.py"):
            write(xpl / "policy/OpenWAM" / name, "# official fixture\n")
        write(xpl / "policy/OpenWAM/deploy.py", (HERE / "fixtures/xpolicylab_openwam_deploy.py").read_bytes())
        write(xpl / "policy/OpenWAM/deploy.yml", "policy_name: OpenWAM\neval_batch: true\n")
        (xpl / "policy/OpenWAM/OpenWAM").mkdir(parents=True)
        git(xpl)
        direct = install_direct_adapter(xpl)
        checkpoint = self.root / "checkpoint"
        write(checkpoint / "config.yaml", "model: t\n")
        write(checkpoint / "normalization_stats.npy", b"normalizer")
        weight = write(checkpoint / "checkpoint_step_1.safetensors", b"weight")
        assets = write(self.root / "assets.json", '{"assets": "fixture"}')
        self.layout = 7
        self.panel = self.write_panel()
        self.config = {
            "schema": "oeh.eval.campaign.v2", "benchmark": "robodojo", "split": "development",
            "robodojo_root": str(robo), "xpolicylab_root": str(xpl), "task": TASK, "seeds": [0],
            "env_cfg": "arx_x5", "assets": {str(assets): sha_file(assets)},
            "identity_files": [str(robo / "env_cfg/arx_x5.yml")],
            "conditions": {DIRECT: {
                "display_name": "OpenWAM direct", "configuration": {},
                "policy": {"kind": "openwam_direct", "dir": str(direct), "env": "fake-env", "eval_env": "fake",
                           "checkpoint_name": "OpenWAM-Alpha-Sim-RoboDojo-2c13022", "checkpoint_dir": str(checkpoint)},
                "model": {"model_id": "OpenWAM", "checkpoint_sha256": hashlib.sha256(sha_file(weight).encode()).hexdigest(),
                          "normalization_sha256": sha_file(checkpoint / "normalization_stats.npy")},
                "inputs": {"permitted_observations": ["vision", "state", "instruction", "task_instruction", "env_idx"],
                           "action_type": "ee", "action_limits": {"gripper": [0, 1], "parity_atol": 1e-5}},
                "budgets": {"max_chunk_steps": 32, "native_step_limit": 400, "eval_num": 1, "wall_seconds": 60},
                "compute": {"policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "fixture", "env_gpu_model": "fixture",
                            "driver_version": "fixture", "simulator_version": "fixture",
                            "policy_env_identity": "fixture", "sim_env_identity": "fixture", "concurrency": 1},
                "evidence_requirements": ["native_result", "initial_observation", "proposed_actions", "runner_log"]}},
            "comparisons": [],
            "layout_selection": {"method": LAYOUT_SELECTION_METHOD, "layout_count": COUNT}}
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": "400"})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def write_panel(self, layout: int | None = None) -> dict:
        layout = self.layout if layout is None else layout
        path = self.robo / f"Assets/Eval_Layout/RoboDojo/arx_x5/0/{TASK}_{layout}.json"
        frozen = {"status": "frozen", "cases": [{"case_id": "x", "role": "real"}]}
        panel = {"schema": "oeh.eval.task_panel.v1", "benchmarks": {
            "robodojo": {"status": "frozen", "cases": [{
                "case_id": f"{TASK}__standard__g0__l{layout}", "role": "real", "domain": TASK, "runtime_task": TASK,
                "variant": "standard", "eval_seed": 0, "layout_id": layout,
                "layout": {"path": str(path.relative_to(self.robo)), "sha256": sha_file(path)}}]},
            "libero": frozen, "libero_plus": frozen, "robotwin": frozen}}
        panel_path = write(self.root / f"panel-{layout}.json", json.dumps(panel))
        return {"path": str(panel_path), "sha256": sha_file(panel_path), "case_id": f"{TASK}__standard__g0__l{layout}"}

    def load(self, **changes) -> RoboDojoConfig:
        config = copy.deepcopy(self.config)
        config["task_panel"] = changes.pop("task_panel", self.panel)
        config.update(changes)
        path = write(self.root / "campaign-config.json", json.dumps(config))
        return RoboDojoConfig.load(path)

    def run_one(self, output: str, **changes) -> dict:
        report = run_campaign(self.load(**changes), self.root / output)
        self.assertEqual(len(report["attempts"]), 1)
        return report["attempts"][0]

    def test_every_attempt_launches_with_the_fault_handler_on(self):
        # A native crash of the policy server left no traceback (finding L13); the handler prints one.
        config = self.load()
        plan = AttemptPlan("a", "development", config.scenario(0, DIRECT), config.conditions[DIRECT],
                           write(self.root / "attempt/.keep", "").parent)
        spec = config.make_scenario().launch(plan, "run-1", self.root / "attempt/sidecar.jsonl")
        self.assertEqual(spec.environment["PYTHONFAULTHANDLER"], "1")

    def test_the_official_seed_manager_leaves_only_the_panel_layout(self):
        """The ids the (re-implemented) official init_eval hands out, given the manifest the runner writes."""
        config = self.load()
        scenario = config.make_scenario()
        plan = AttemptPlan("a", "development", config.scenario(0, DIRECT), config.conditions[DIRECT],
                           write(self.root / "attempt/.keep", "").parent)
        record = scenario.write_resume_manifest(plan, "run-1")
        manifest = json.loads(Path(record["manifest_path"]).read_text())
        self.assertEqual(manifest["abandoned_layout_ids"], [i for i in range(COUNT) if i != self.layout])
        self.assertEqual((manifest["success_nums"], manifest["fail_nums"], manifest["details"]), (0, 0, {}))
        self.assertNotIn("save_dir", manifest)
        layouts = self.robo / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
        self.assertEqual(official.init_eval(layouts, TASK, [], manifest["abandoned_layout_ids"]), [self.layout])
        self.assertEqual(official_layout_files(self.robo, "arx_x5", 0, TASK)[self.layout].name,
                         f"{TASK}_{self.layout}.json")
        # The path is where main.py looks: <root>/eval_result/RoboDojo/<task>/<policy>/<config_name>/<seed>_<info>/.
        self.assertEqual(Path(record["manifest_path"]).relative_to(self.robo).parts[:6],
                         ("eval_result", "RoboDojo", TASK, "OEHEvalOpenWAM", "arx_x5",
                          "0_ckpt_name=OpenWAM-Alpha-Sim-RoboDojo-2c13022,action_type=ee"))
        self.assertEqual((plan.output / "resume-manifest.json").read_bytes(), Path(record["manifest_path"]).read_bytes())
        self.assertEqual(record["manifest_sha256"], sha_file(Path(record["manifest_path"])))

    def test_one_attempt_runs_exactly_its_layout_and_seals_the_manifest(self):
        row = self.run_one("run", )
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual(row["native"]["actual_layout"], str(self.layout))
        selection = row["layout_selection"]
        self.assertEqual((selection["layout_id"], selection["layout_count"]), (self.layout, COUNT))
        self.assertTrue(selection["manifest_matches"])
        attempt = self.root / "run/attempts" / row["attempt_id"]
        seal = validate_record(attempt)["seal"]
        self.assertEqual(seal["attachments"]["resume_manifest"]["sha256"], selection["manifest_sha256"])
        manifest = json.loads((attempt / seal["attachments"]["resume_manifest"]["path"]).read_text())
        self.assertEqual(manifest["run_id"], row["run_id"])
        result = json.loads(Path(row["native"]["evidence_path"]).read_text())
        self.assertEqual((result["eval_time"], len(result["details"])), (1, 1))  # one episode only
        log = (attempt / "runner.log").read_text()
        self.assertIn("[main] resuming from manifest", log)
        self.assertIn(f"remaining=1/{COUNT}", log)
        self.assertFalse(Path(selection["manifest_path"]).exists())  # the official loop removed it at the end
        frozen = json.loads((self.root / "run/campaign.json").read_text())["frozen"]["shared"]
        self.assertEqual(frozen["layout_selection"], {"method": LAYOUT_SELECTION_METHOD, "layout_count": COUNT})
        self.assertIn(str(self.robo / "env/seed_manager/seed_manager.py"), frozen["files_sha256"])

    def test_layout_zero_also_goes_through_the_manifest(self):
        self.layout = 0
        row = self.run_one("zero", task_panel=self.write_panel(0))
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual(row["native"]["actual_layout"], "0")
        self.assertEqual(row["layout_selection"]["layout_id"], 0)

    def test_an_unstable_layout_leaves_no_result_and_is_not_replaced(self):
        with patch.dict(os.environ, {"FAKE_UNSTABLE_LAYOUTS": str(self.layout)}):
            row = self.run_one("unstable")
        # No episode ran: RoboDojo counted the layout unstable at reset and judged nothing. The benchmark voided it
        # (panel60: record and exclude, never replace), so it is neither arm's failure (review 2026-09-28, P1-B).
        self.assertEqual((row["status"], row["failure_class"]), ("unjudged", "benchmark_void"))
        self.assertIn("native episode voided by the benchmark", row["status_reason"])
        self.assertIsNone(row["native"]["actual_layout"])
        self.assertEqual(row["action_sha256"], [])
        log = (self.root / "unstable/attempts" / row["attempt_id"] / "runner.log").read_text()
        self.assertIn("Unstable nums: 1", log)
        self.assertIn("No more seeds to run", log)

    def test_a_loop_that_ignores_the_manifest_is_caught(self):
        with patch.dict(os.environ, {"FAKE_IGNORE_MANIFEST": "1"}):
            row = self.run_one("ignored")
        # The loop ran layout 0: the judge refuses the result, and the log lacks the manifest lines.
        self.assertEqual(row["status"], "unjudged")
        self.assertIn(f"differs from frozen panel layout {self.layout}", row["status_reason"])
        self.assertTrue(any("runner.log lacks" in issue for issue in row["evidence_issues"]))

    def test_judge_refuses_a_layout_other_than_the_panel_case(self):
        result = write(self.root / "native.json", json.dumps({
            "eval_time": 1, "success_rate": 1.0, "details": {"0": {"layout_id": self.layout + 1, "success": True,
                                                                   "score": 1.0}}}))
        config = self.load()
        plan = AttemptPlan("j", "development", config.scenario(0, DIRECT), config.conditions[DIRECT], self.root / "j")
        outcome = RoboDojoJudge(expected_layout=str(self.layout)).read_native(plan, result)
        self.assertFalse(outcome.valid)
        self.assertIn(f"differs from frozen panel layout {self.layout}", outcome.reason)
        self.assertTrue(config.make_judge().read_native(plan, write(result, json.dumps({
            "eval_time": 1, "success_rate": 0.0, "details": {"0": {"layout_id": self.layout, "success": False,
                                                                   "score": 0.0}}}))).valid)

    def test_preflight_refuses_a_changed_layout_directory_or_result_directory_name(self):
        config = self.load(layout_selection={"method": LAYOUT_SELECTION_METHOD, "layout_count": COUNT + 1})
        plan = AttemptPlan("p", "development", config.scenario(0, DIRECT), config.conditions[DIRECT], self.root / "p")
        self.assertTrue(any("enumerates 12 layouts" in issue for issue in config.make_scenario().preflight(plan)))
        write(self.robo / "scripts/internal/run_policy_eval.sh", "#!/bin/bash\nadditional_info=other\n")
        config = self.load()
        self.assertTrue(any("run_policy_eval.sh" in issue for issue in config.make_scenario().preflight(plan)))

    def test_an_existing_manifest_for_the_run_id_is_never_reused(self):
        config = self.load()
        scenario = config.make_scenario()
        output = write(self.root / "twice/.keep", "").parent
        plan = AttemptPlan("t", "development", config.scenario(0, DIRECT), config.conditions[DIRECT], output)
        scenario.write_resume_manifest(plan, "run-2")
        with self.assertRaises(FileExistsError):
            scenario.write_resume_manifest(plan, "run-2")

    def test_config_refuses_layout_selection_without_a_panel_or_out_of_range(self):
        with self.assertRaises(ValueError):
            self.load(layout_selection={"method": "something-else", "layout_count": COUNT})
        with self.assertRaises(ValueError):
            self.load(layout_selection={"method": LAYOUT_SELECTION_METHOD, "layout_count": self.layout})
        config = copy.deepcopy(self.config)
        path = write(self.root / "no-panel.json", json.dumps(config))
        with self.assertRaises(ValueError):
            RoboDojoConfig.load(path)


if __name__ == "__main__":
    unittest.main()
