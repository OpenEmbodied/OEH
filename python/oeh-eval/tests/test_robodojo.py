import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval.campaign import run_attempt, run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.install import install_direct_adapter, install_oeh_adapter
from oeh_eval.record import encoded, sha_bytes, sha_file, validate_record
from oeh_eval.report import campaign_report
from oeh_eval.robodojo import RoboDojoConfig, RoboDojoJudge, RoboDojoScenario
from oeh_eval.robodojo_summary import run_official_summary

CONDITIONS = ("openwam_alpha_direct", "openwam_alpha_oeh_fast", "gpt_openwam_oeh_slow")


def fake_git(path):
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    (path / ".source").write_text("fixture\n")
    subprocess.run(["git", "-C", str(path), "add", ".source"], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=OEH Eval Test",
                    "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"], check=True)


class RoboDojoIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.benchmark = self.root / "RoboDojo"
        self.xpl = self.root / "XPolicyLab"
        fake_git(self.benchmark)
        fake_git(self.xpl)
        (self.benchmark / "scripts").mkdir()
        (self.benchmark / "scripts/internal").mkdir()
        (self.benchmark / "scripts/internal/summarize_result.py").write_text(
            'import os\nfrom pathlib import Path\n'
            'root = Path(os.environ["ROBODOJO_EVAL_ROOT"])\n'
            '(root / "_summary.md").write_text("native summarizer fixture\\n")\n')
        (self.benchmark / "src/eval_client").mkdir(parents=True)
        (self.benchmark / "src/eval_client/main.py").write_text("# fake official runner\n")
        script = self.benchmark / "scripts/robodojo.sh"
        action_hash = sha_bytes(encoded({"joint": [0.1, 0.2]}))
        observation_hash = sha_bytes(encoded({"vision": {}, "state": {}}))
        script.write_text('''#!/bin/bash
set -euo pipefail
policy=""; task=""; seed=""; env_cfg=""; ckpt=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --policy-dir) policy="$2"; shift 2 ;;
    --task) task="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --env-cfg) env_cfg="$2"; shift 2 ;;
    --ckpt) ckpt="$2"; shift 2 ;;
    *) shift ;;
  esac
done
reports="$(dirname "$OEH_EVAL_EVENTS")"
if [[ -n "${OEH_OPENWAM_MANIFEST:-}" ]]; then
  # Shared serving (plan B, 2026-11-03): the policy process leases its own session from the manifest the launcher
  # names and records it; this fake holds it for the fake episode and releases at exit.
  "PYTHON_BIN" -c 'import os, pathlib; from oeh_policy.openwam_protocol import SessionLease, record_dir_from_env; \
lease = SessionLease(pathlib.Path(os.environ["OEH_OPENWAM_MANIFEST"]), os.environ["OEH_OPENWAM_ATTEMPT"], record_dir=record_dir_from_env()); \
lease.acquire(); lease.write_record()'
fi
if [[ "${FAKE_NO_RUNTIME_REPORT:-}" != 1 ]]; then
  # What the policy server hands OpenWAM and what the eval client was launched with.
  replan="${FAKE_REPLAN_STEPS:-null}"
  [[ "$OEH_EVAL_CONDITION" == "${FAKE_DRIFT_CONDITION:-none}" ]] && replan=8
  printf '{"schema":"oeh.eval.runtime_config.v1","entry":"openwam_model","constructor_args":{"ckpt_name":"%s","env_cfg_type":"%s","seed":%s,"task_name":"%s","replan_steps":%s,"port":%s},"environment":{}}\n' \
    "$ckpt" "$env_cfg" "$seed" "$task" "$replan" "$RANDOM" > "$reports/runtime-config-policy.json"
  step_lim="${OEH_EVAL_STEP_LIMIT_OVERRIDE:-${FAKE_STEP_LIM:-1000}}"  # the OEH client sets the override
  printf '{"schema":"oeh.eval.runtime_config.v1","entry":"eval_client","argv":["src/eval_client/main.py","--task_name","%s","--env_cfg_type","%s","--num_envs","1","--seed","%s","--port","%s"],"effective":{"step_lim":%s}}\n' \
    "$task" "$env_cfg" "$seed" "$RANDOM" "$step_lim" > "$reports/runtime-config-env.json"
fi
name="$(basename "$policy")"
dest="eval_result/RoboDojo/$task/$name/arx_x5/${seed}_fixed/$ROBODOJO_RUN_ID"
mkdir -p "$dest"
layout="$seed"
if [[ "${FAKE_LAYOUT_MISMATCH:-}" == 1 && "$OEH_EVAL_CONDITION" == openwam_alpha_oeh_fast ]]; then
  layout=$((seed + 99))
fi
if [[ "${FAKE_NO_RESULT:-}" != 1 ]]; then
  printf '{"eval_time":1,"success_rate":1.0,"details":{"0":{"layout_id":%s,"success":true,"score":1.0}}}\n' "$layout" > "$dest/_result.json"
fi
printf '{"kind":"observation","payload":{"sha256":"OBS_HASH","descriptor":{"vision":{},"state":{}},"fields":["state","vision"],"files":[]}}\n' > "$OEH_EVAL_EVENTS"
printf '{"kind":"action_proposed","payload":{"index":0,"sha256":"ACTION_HASH","action":{"joint":[0.1,0.2]}}}\n' >> "$OEH_EVAL_EVENTS"
if [[ "$OEH_EVAL_CONDITION" != openwam_alpha_direct ]]; then
  printf '{"kind":"oeh_admission","payload":{"verdict":"allow","trace_id":"t","action_index":0,"proposed_action_sha256":"ACTION_HASH"}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"oeh_receipt","payload":{"trace_id":"t","executed_action_sha256":"ACTION_HASH"}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"action_executed","payload":{"sha256":"ACTION_HASH","action":{"joint":[0.1,0.2]},"trace_id":"t"}}\n' >> "$OEH_EVAL_EVENTS"
fi
'''.replace("ACTION_HASH", action_hash).replace("OBS_HASH", observation_hash)
           .replace("PYTHON_BIN", sys.executable))
        script.chmod(0o755)
        checkpoint = self.root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.yaml").write_text("model: test\n")
        (checkpoint / "normalization_stats.npy").write_bytes(b"normalizer")
        normalizer_hash = sha_file(checkpoint / "normalization_stats.npy")
        weight = checkpoint / "checkpoint_step_1.safetensors"
        weight.write_bytes(b"weight")
        weight_set_hash = hashlib.sha256(sha_file(weight).encode()).hexdigest()
        asset_manifest = self.root / "assets.json"
        asset_manifest.write_text('{"assets": "fixture"}')
        original = self.xpl / "policy/OpenWAM"
        (original / "OpenWAM").mkdir(parents=True)
        for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh",
                     "model.py", "deploy.py"):
            (original / name).write_text("# official fixture\n")
        (original / "deploy.py").write_bytes(
            (Path(__file__).parent / "fixtures/xpolicylab_openwam_deploy.py").read_bytes())
        (original / "deploy.yml").write_text("policy_name: OpenWAM\neval_batch: true\n")
        direct_policy_dir = install_direct_adapter(self.xpl)
        oeh_source = self.xpl / "policy/OEH"
        oeh_source.mkdir(parents=True)
        for file in ("eval.sh", "deploy.py", "model.py", "setup_eval_policy_server.sh",
                     "setup_eval_env_client.sh"):
            (oeh_source / file).write_text("# fake external OEH adapter\n")
        (oeh_source / "deploy.yml").write_text("policy_name: OEH\neval_batch: false\n")
        oeh_policy_dir = install_oeh_adapter(self.xpl, "OEH")
        conditions = {}
        for index, name in enumerate(CONDITIONS):
            policy_dir = direct_policy_dir if index == 0 else oeh_policy_dir
            conditions[name] = {"display_name": name, "policy": {
                                "kind": "openwam_direct" if index == 0 else "oeh",
                                "dir": str(policy_dir), "env": "fake-env", "eval_env": "fake",
                                "checkpoint_name": "frozen", "checkpoint_dir": str(checkpoint),
                                "endpoint": None if index == 0 else "uds:///oeh.sock"},
                                "model": {"checkpoint_sha256": weight_set_hash,
                                          "normalization_sha256": normalizer_hash,
                                          "model_id": "OpenWAM-alpha",
                                          **({"gpt_model_id": "test-gpt", "gpt_provider": "test",
                                              "gpt_inputs": ["camera"], "usage_source": "test"} if index == 2 else {})},
                                "inputs": {"permitted_observations": ["vision", "state", "instruction", "task_instruction", "env_idx"],
                                           "action_type": "ee", "action_limits": {"gripper": [0, 1], "parity_atol": 0.00001}},
                                "budgets": {"max_chunk_steps": 32, "native_step_limit": 1000, "wall_seconds": 20},
                                "compute": {"policy_gpu": 0, "env_gpu": 0,
                                            "policy_gpu_model": "fixture", "env_gpu_model": "fixture",
                                            "driver_version": "fixture", "simulator_version": "fixture",
                                            "policy_env_identity": "fixture", "sim_env_identity": "fixture",
                                            "concurrency": 1},
                                "evidence_requirements": ["native_result", "initial_observation", "proposed_actions",
                                                          "runner_log"] if index == 0 else
                                                         ["native_result", "initial_observation", "proposed_actions",
                                                          "executed_actions", "oeh_admission", "oeh_receipt", "runner_log"],
                                "configuration": {"mode": "slow" if index == 2 else "fast"} if index else {}}
        config = {"schema": "oeh.eval.campaign.v2", "benchmark": "robodojo", "split": "development",
                  "robodojo_root": str(self.benchmark), "xpolicylab_root": str(self.xpl),
                  "task": "stack_bowls", "seeds": [0, 1], "env_cfg": "arx_x5", "action_type": "ee",
                  "assets": {str(asset_manifest): sha_file(asset_manifest)},
                  "conditions": conditions,
                  "comparisons": [{"id": "parity_1_2", "left": CONDITIONS[0], "right": CONDITIONS[1],
                                   "match_on": ["actual_layout", "initial_observation_sha256", "seed"],
                                   "require_equal": ["model.checkpoint_sha256", "model.normalization_sha256",
                                                     "inputs.permitted_observations", "inputs.action_limits",
                                                     "budgets", "compute"]},
                                  {"id": "condition_2_3", "left": CONDITIONS[1], "right": CONDITIONS[2],
                                   "match_on": ["actual_layout", "initial_observation_sha256"]}]}
        self.config_path = self.root / "campaign-config.json"
        self.config_path.write_text(json.dumps(config))

    def tearDown(self):
        self.temp.cleanup()

    def test_three_conditions_match_by_layout_and_initial_observation(self):
        config = RoboDojoConfig.load(self.config_path)
        output = self.root / "campaign"
        result = run_campaign(config, output)
        self.assertEqual(len(result["attempts"]), 6)
        self.assertEqual(result["matched_comparisons"]["0"]["parity_1_2"]["status"], "matched")
        self.assertTrue(result["matched_comparisons"]["0"]["parity_1_2"]["action_parity_exact"])
        self.assertTrue(result["matched_comparisons"]["0"]["parity_1_2"]["action_parity_within_tolerance"])
        self.assertIsNone(result["conditions"][CONDITIONS[0]]["known_tokens"])
        self.assertEqual(result["conditions"][CONDITIONS[0]]["unknown_usage_attempts"], 2)
        self.assertEqual(result["conditions"][CONDITIONS[1]]["evidence_complete"], 2)
        self.assertEqual(result["conditions"][CONDITIONS[2]]["gpt_usage_unknown_attempts"], 2)
        self.assertEqual(len(run_campaign(config, output)["attempts"]), 6)  # resume is idempotent

    def test_each_execution_gets_its_own_native_run_id(self):
        output = self.root / "run-ids"
        report = run_campaign(RoboDojoConfig.load(self.config_path), output)
        direct = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[0] and row["seed"] == 0)
        self.assertEqual(direct["attempt_id"], "oeheval-stack_bowls-0-" + CONDITIONS[0])  # stable for pairing
        self.assertRegex(direct["run_id"], r"^oeheval-stack_bowls-0-openwam_alpha_direct\.r[0-9a-f]{8}$")
        self.assertEqual(Path(direct["native"]["evidence_path"]).parent.name, direct["run_id"])
        self.assertEqual(len({row["run_id"] for row in report["attempts"]}), 6)

    def test_campaign_identity_hashes_only_the_modules_an_attempt_executes(self):
        from oeh_eval.robodojo import EXECUTION_MODULES
        output = self.root / "identity"
        run_campaign(RoboDojoConfig.load(self.config_path), output, stop_after=1)
        identity = json.loads((output / "campaign.json").read_text())
        hashed = {Path(path).name for path in identity["frozen"]["shared"]["files_sha256"] if "/oeh_eval/" in path}
        self.assertEqual(hashed, {f"{name}.py" for name in EXECUTION_MODULES})
        all_hashed = {Path(path).name for path in identity["frozen"]["shared"]["files_sha256"]}
        self.assertTrue({"vulkan_compat.py", "vulkan_driver_compat.py", "vulkan_probe.py"} <= all_hashed)
        self.assertFalse(hashed & {"tables.py", "figures.py", "matrix.py", "matrix_emit.py", "report.py"})

    def test_stop_predicate_is_asked_before_each_launch(self):
        config = RoboDojoConfig.load(self.config_path)
        report = run_campaign(config, self.root / "stop-before", should_stop=lambda: True)
        self.assertEqual(report["attempts"], [])
        self.assertFalse(any((self.root / "stop-before/attempts").iterdir()))
        seen = []
        report = run_campaign(config, self.root / "stop-after-two", on_attempt=lambda interim: seen.append(
            len(interim["attempts"])), should_stop=lambda: len(seen) >= 2)
        self.assertEqual((seen, len(report["attempts"])), ([1, 2], 2))
        self.assertEqual(len(run_campaign(config, self.root / "stop-after-two")["attempts"]), 6)

    def test_leftovers_under_the_execution_run_id_fail_preflight(self):
        run_id = "oeheval-stack_bowls-0-" + CONDITIONS[0] + ".rdeadbeef"
        leftover = self.benchmark / "eval_result/RoboDojo/stack_bowls/OEHEvalOpenWAM/arx_x5/0_fixed" / run_id
        leftover.mkdir(parents=True)
        (leftover / "_result.json").write_text('{"eval_time":1,"success_rate":1.0,"details":{}}')
        with patch("oeh_eval.campaign._execution_id", side_effect=lambda attempt: attempt + ".rdeadbeef"):
            report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "leftovers", stop_after=1)
        direct = report["attempts"][0]
        self.assertEqual(direct["status"], "preflight_failed")
        self.assertIn(f"native output for execution {run_id} already exists", direct["status_reason"])

    def test_additional_model_calls_and_attributed_cost_are_reported(self):
        script = self.benchmark / "scripts/robodojo.sh"
        script.write_text(script.read_text() + '''
if [[ "$OEH_EVAL_CONDITION" == gpt_openwam_oeh_slow ]]; then
  printf '{"kind":"model_call","payload":{"model_id":"test-gpt","request_id":"gpt-req","input_sha256":"INPUT_HASH","duration_ms":12}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"usage","payload":{"request_id":"gpt-req","model_id":"test-gpt","total_tokens":20,"cost_usd":0.02}}\n' >> "$OEH_EVAL_EVENTS"
fi
'''.replace("INPUT_HASH", "a" * 64))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "gpt-usage")
        slow = report["conditions"][CONDITIONS[2]]
        self.assertEqual(slow["gpt_calls_known"], 2)
        self.assertEqual(slow["gpt_tokens_known"], 40)
        self.assertAlmostEqual(slow["gpt_cost_usd_known"], 0.04)
        self.assertEqual(slow["gpt_usage_unknown_attempts"], 0)
        self.assertEqual(slow["additional_model"]["gpt_model_id"], "test-gpt")
        script.write_text(script.read_text().replace('"request_id":"gpt-req","model_id":"test-gpt"',
                                                    '"request_id":"unmatched","model_id":"test-gpt"'))
        unmatched = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "unmatched-gpt-usage")
        self.assertIsNone(unmatched["conditions"][CONDITIONS[2]]["gpt_tokens_known"])
        self.assertIsNone(unmatched["conditions"][CONDITIONS[2]]["gpt_cost_usd_known"])
        self.assertEqual(unmatched["conditions"][CONDITIONS[2]]["gpt_usage_unknown_attempts"], 2)

    def test_fourth_condition_requires_only_configuration(self):
        data = json.loads(self.config_path.read_text())
        data["conditions"]["future_condition_4"] = json.loads(json.dumps(data["conditions"][CONDITIONS[1]]))
        data["conditions"]["future_condition_4"]["display_name"] = "Future configured condition"
        data["conditions"]["future_condition_4"]["configuration"] = {"mode": "future"}
        data["comparisons"].append({"id": "future_vs_fast", "left": CONDITIONS[1],
                                    "right": "future_condition_4",
                                    "match_on": ["actual_layout", "initial_observation_sha256"],
                                    "require_equal": ["inputs.action_limits"]})
        self.config_path.write_text(json.dumps(data))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "four-condition")
        self.assertEqual(len(report["attempts"]), 8)
        self.assertEqual(report["conditions"]["future_condition_4"]["attempted"], 2)
        self.assertEqual(report["matched_comparisons"]["1"]["future_vs_fast"]["status"], "matched")
        self.assertTrue(report["all_attempts_recorded"])

    def test_comparison_settings_are_scoped_and_do_not_block_other_conditions(self):
        data = json.loads(self.config_path.read_text())
        data["conditions"][CONDITIONS[1]]["compute"]["policy_gpu_model"] = "different"
        self.config_path.write_text(json.dumps(data))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "config-mismatch")
        self.assertEqual(len(report["attempts"]), 6)
        pair = report["matched_comparisons"]["0"]["parity_1_2"]
        self.assertEqual(pair["status"], "configuration_mismatch")
        self.assertIn("compute", [item["field"] for item in pair["mismatches"]])
        self.assertEqual(report["matched_comparisons"]["0"]["condition_2_3"]["status"], "matched")

    def test_sealed_completion_uses_configured_condition_count(self):
        data = json.loads(self.config_path.read_text())
        data["split"] = "sealed"
        data["conditions"]["future_condition_4"] = json.loads(json.dumps(data["conditions"][CONDITIONS[1]]))
        data["conditions"]["future_condition_4"]["configuration"] = {"mode": "future"}
        self.config_path.write_text(json.dumps(data))
        output = self.root / "sealed-four"
        report = run_campaign(RoboDojoConfig.load(self.config_path), output)
        self.assertEqual(len(report["attempts"]), 8)
        self.assertTrue(report["all_attempts_recorded"])
        self.assertTrue((output / "report.json").is_file())
        (output / "report.json").unlink()
        attempt = next((output / "attempts").iterdir())
        removed = self.root / "temporarily-removed"
        attempt.rename(removed)
        with self.assertRaisesRegex(ValueError, "closed"):
            campaign_report(output)
        self.assertFalse((output / "report.json").exists())

    def test_sealed_campaign_does_not_publish_interim_report(self):
        data = json.loads(self.config_path.read_text())
        data["split"] = "sealed"
        self.config_path.write_text(json.dumps(data))
        output = self.root / "sealed-no-interim"
        seen = []

        def checked_attempt(*args):
            seen.append((output / "report.json").exists())
            return run_attempt(*args)

        with patch("oeh_eval.campaign.run_attempt", side_effect=checked_attempt):
            report = run_campaign(RoboDojoConfig.load(self.config_path), output)
        self.assertEqual(len(seen), 6)
        self.assertFalse(any(seen))
        self.assertTrue(report["all_attempts_recorded"])

    def test_one_condition_freeze_failure_is_retained_without_blocking_others(self):
        data = json.loads(self.config_path.read_text())
        data["conditions"][CONDITIONS[2]]["model"]["checkpoint_sha256"] = "0" * 64
        self.config_path.write_text(json.dumps(data))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "freeze-failed")
        self.assertEqual(len(report["attempts"]), 6)
        self.assertEqual(report["conditions"][CONDITIONS[2]]["all_attempt_reliability"], 0)
        self.assertEqual(report["conditions"][CONDITIONS[0]]["native_valid"], 2)
        self.assertEqual(report["conditions"][CONDITIONS[1]]["native_valid"], 2)
        failed = [row for row in report["attempts"] if row["condition"] == CONDITIONS[2]]
        self.assertTrue(all(row["status"] == "preflight_failed" for row in failed))

    def test_one_condition_launch_exception_does_not_stop_campaign(self):
        original = RoboDojoScenario.launch

        def launch(scenario, plan, run_id, sidecar):
            if plan.condition.id == CONDITIONS[1]:
                raise RuntimeError("condition-specific launch failed")
            return original(scenario, plan, run_id, sidecar)

        with patch.object(RoboDojoScenario, "launch", launch):
            report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "launch-exception")
        self.assertEqual(len(report["attempts"]), 6)
        self.assertEqual(report["conditions"][CONDITIONS[0]]["native_valid"], 2)
        self.assertEqual(report["conditions"][CONDITIONS[2]]["native_valid"], 2)
        failed = [row for row in report["attempts"] if row["condition"] == CONDITIONS[1]]
        self.assertTrue(all(row["status"] == "aborted" for row in failed))
        self.assertEqual(report["matched_comparisons"]["0"]["parity_1_2"]["status"],
                         "invalid_native_attempt")

    def test_nonzero_runner_with_a_valid_native_result_is_judged_and_keeps_its_exit(self):
        script = self.benchmark / "scripts/robodojo.sh"
        script.write_text(script.read_text() + '''
if [[ "$OEH_EVAL_CONDITION" == openwam_alpha_oeh_fast ]]; then
  exit 7
fi
''')
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "nonzero-runner")
        fast = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[1])
        # Review 2026-09-28 (e1): the benchmark judged this episode, so its result counts; the exit stays visible.
        self.assertEqual((fast["status"], fast["failure_class"], fast["runner_issue"]), ("completed", None,
                                                                                         "runner exited 7"))
        self.assertTrue(fast["native"]["valid"])
        self.assertTrue(fast["evidence_complete"])
        pair = report["matched_comparisons"]["0"]["parity_1_2"]
        self.assertEqual(pair["status"], "matched")
        self.assertEqual(report["conditions"][CONDITIONS[2]]["completed"], 2)

    def test_preflight_failure_is_preserved(self):
        data = json.loads(self.config_path.read_text())
        data["conditions"][CONDITIONS[2]]["configuration"] = {}
        self.config_path.write_text(json.dumps(data))
        config = RoboDojoConfig.load(self.config_path)
        report = run_campaign(config, self.root / "failed", stop_after=3)
        self.assertEqual(report["conditions"][CONDITIONS[2]]["attempted"], 1)
        self.assertEqual(report["conditions"][CONDITIONS[2]]["all_attempt_reliability"], 0)
        row = next(r for r in report["attempts"] if r["condition"] == CONDITIONS[2])
        self.assertEqual(row["status"], "preflight_failed")

    def test_native_judge_rejects_multiple_details(self):
        config = RoboDojoConfig.load(self.config_path)
        plan = AttemptPlan("native-check", config.split, config.scenario(0, CONDITIONS[0]),
                           config.conditions[CONDITIONS[0]], self.root / "native-check")
        result_path = self.root / "native.json"
        result_path.write_text(json.dumps({"eval_time": 2, "success_rate": 0.5,
                                           "details": {"0": {"layout_id": 0, "success": True,
                                                             "score": 1.0},
                                                       "1": {"layout_id": 1, "success": False,
                                                             "score": 0.0}}}))
        outcome = RoboDojoJudge().read_native(plan, result_path)
        self.assertFalse(outcome.valid)
        self.assertIn("one native detail", outcome.reason)

    def test_direct_adapter_keeps_openwam_model_and_single_environment(self):
        target = self.xpl / "policy/OEHEvalOpenWAM"
        self.assertIn("policy_name: OEHEvalOpenWAM", (target / "deploy.yml").read_text())
        self.assertIn("eval_batch: false", (target / "deploy.yml").read_text())
        self.assertIn("XPolicyLab.policy.OpenWAM.model", (target / "model.py").read_text())
        self.assertTrue((target / "OpenWAM").is_symlink())

    def test_direct_condition_rejects_replaced_deployment_entrypoint(self):
        (self.xpl / "policy/OEHEvalOpenWAM/deploy.py").write_text("# substituted deploy loop\n")
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "replaced-direct")
        direct = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[0])
        self.assertEqual(direct["status"], "preflight_failed")
        self.assertEqual(report["matched_comparisons"]["0"]["parity_1_2"]["status"],
                         "invalid_native_attempt")

    def test_oeh_condition_rejects_replaced_boundary_entrypoint(self):
        (self.xpl / "policy/OEHEvalOEH/deploy.py").write_text("# bypassed boundary\n")
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "replaced-oeh")
        fast = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[1])
        slow = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[2])
        self.assertEqual(fast["status"], "preflight_failed")
        self.assertEqual(slow["status"], "preflight_failed")
        self.assertIn("deploy.py differs", fast["status_reason"])

    def test_oeh_condition_rejects_changed_official_episode_loop(self):
        (self.xpl / "policy/OpenWAM/deploy.py").write_text("# changed loop\n")
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "changed-loop")
        self.assertEqual(len(report["attempts"]), len(CONDITIONS) * 2)
        self.assertTrue(all(row["status"] == "preflight_failed" for row in report["attempts"]))
        self.assertTrue(all("official OpenWAM eval_one_episode" in row["status_reason"]
                            for row in report["attempts"]))

    def test_oeh_condition_rejects_evaluator_field_in_permitted_inputs(self):
        data = json.loads(self.config_path.read_text())
        data["conditions"][CONDITIONS[1]]["inputs"]["permitted_observations"].append("reward")
        self.config_path.write_text(json.dumps(data))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "privileged-input")
        fast = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[1])
        self.assertEqual(fast["status"], "preflight_failed")
        self.assertIn("permitted observations", fast["status_reason"])
        self.assertEqual(report["conditions"][CONDITIONS[2]]["completed"], 2)

    def test_layout_mismatch_preserves_other_conditions_and_seeds(self):
        old = os.environ.get("FAKE_LAYOUT_MISMATCH")
        os.environ["FAKE_LAYOUT_MISMATCH"] = "1"
        try:
            config = RoboDojoConfig.load(self.config_path)
            output = self.root / "mismatch"
            result = run_campaign(config, output)
        finally:
            if old is None:
                os.environ.pop("FAKE_LAYOUT_MISMATCH", None)
            else:
                os.environ["FAKE_LAYOUT_MISMATCH"] = old
        self.assertEqual(len(result["attempts"]), 6)
        self.assertEqual(result["matched_comparisons"]["0"]["parity_1_2"]["status"], "layout_mismatch")
        self.assertEqual(result["conditions"][CONDITIONS[2]]["attempted"], 2)

    def test_eval_client_step_limit_must_be_the_frozen_one(self):
        with patch.dict(os.environ, {"FAKE_STEP_LIM": "900"}):
            report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "step-limit")
        self.assertEqual(len(report["attempts"]), 6)
        self.assertTrue(all(row["status"] == "preflight_failed" for row in report["attempts"]))
        self.assertTrue(all("step_lim: ran 900, frozen 1000" in row["status_reason"] for row in report["attempts"]))

    def test_step_limit_override_reaches_the_eval_client_and_labels_the_report(self):
        plain = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "plain")
        self.assertNotIn("step_limit", plain)
        config = json.loads(self.config_path.read_text())
        for condition in config["conditions"].values():
            condition["budgets"].update(native_step_limit=3000, step_limit_override=3000)
        self.config_path.write_text(json.dumps(config))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "unlimited")
        self.assertTrue(all(row["status"] == "completed" for row in report["attempts"]))
        self.assertEqual(report["step_limit"], {"override": [3000], "label": "无行数上限",
                                                "text": "step_limit=3000（无行数上限）"})

    def test_apply_step_limit_override_sets_only_the_limit(self):
        from oeh_eval.runtime_config import apply_step_limit_override
        env = type("Env", (), {"step_lim": 800})()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OEH_EVAL_STEP_LIMIT_OVERRIDE", None)
            self.assertIsNone(apply_step_limit_override(env))
        self.assertEqual(env.step_lim, 800)
        with patch.dict(os.environ, {"OEH_EVAL_STEP_LIMIT_OVERRIDE": "3000"}):
            self.assertEqual(apply_step_limit_override(env), {"from": 800, "to": 3000})
        self.assertEqual(env.step_lim, 3000)

    def test_unreported_runtime_config_fails_preflight(self):
        with patch.dict(os.environ, {"FAKE_NO_RUNTIME_REPORT": "1"}):
            report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "unreported")
        self.assertTrue(all(row["status"] == "preflight_failed" for row in report["attempts"]))
        self.assertTrue(all("not reported" in row["status_reason"] for row in report["attempts"]))

    def test_openwam_arguments_that_differ_between_conditions_block_the_pair(self):
        with patch.dict(os.environ, {"FAKE_DRIFT_CONDITION": CONDITIONS[1]}):
            report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "drift")
        # Each attempt ran as frozen on its own; only the comparison exposes the difference.
        self.assertTrue(all(row["status"] == "completed" for row in report["attempts"]))
        for comparison in ("parity_1_2", "condition_2_3"):
            pair = report["matched_comparisons"]["0"][comparison]
            self.assertEqual(pair["status"], "runtime_config_mismatch")
            self.assertEqual([m["field"] for m in pair["mismatches"]], ["openwam.replan_steps"])
        self.assertEqual(report["matched_comparisons"]["0"]["parity_1_2"]["mismatches"][0]["right"], 8)

    def test_runner_launch_error_is_sealed_as_aborted_attempt(self):
        config = RoboDojoConfig.load(self.config_path)
        scenario = RoboDojoScenario(config)
        scenario.command = lambda plan, run_id: [str(self.root / "missing-runner")]
        output = self.root / "launch-error"
        output.mkdir()
        (output / "attempts").mkdir()
        plan = AttemptPlan("oeheval-stack-bowls-0-openwam_alpha_direct", config.split,
                           config.scenario(0, CONDITIONS[0]), config.conditions[CONDITIONS[0]],
                           output / "attempts/oeheval-stack-bowls-0-openwam_alpha_direct")
        path = run_attempt(plan, scenario, RoboDojoJudge(), config.freeze(), None)
        record = validate_record(path)
        self.assertEqual(record["seal"]["status"], "aborted")
        self.assertFalse(record["seal"]["native_outcome"]["valid"])
        self.assertIn("runner launch failed", record["seal"]["status_reason"])
        self.assertIn("missing required evidence: native_result", record["seal"]["evidence_issues"])
        self.assertIn("runner launch failed", (path / "evidence/runner_log").read_text())

    def test_invalid_oeh_receipt_is_preserved_and_blocks_pair(self):
        script = self.benchmark / "scripts/robodojo.sh"
        content = script.read_text()
        action_hash = sha_bytes(encoded({"joint": [0.1, 0.2]}))
        script.write_text(content.replace(f'"executed_action_sha256":"{action_hash}"',
                                          '"executed_action_sha256":"' + '0' * 64 + '"'))
        report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "invalid-receipt")
        self.assertEqual(len(report["attempts"]), 6)
        self.assertEqual(report["matched_comparisons"]["0"]["parity_1_2"]["status"], "invalid_evidence")
        fast = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[1])
        self.assertEqual(fast["status"], "invalid_evidence")
        self.assertEqual(fast["sealed_status"], "invalid_evidence")
        self.assertIn("receipt", fast["status_reason"])
        self.assertTrue(fast["evidence_issues"])
        self.assertFalse(fast["evidence_complete"])
        self.assertTrue(fast["native"]["valid"])
        self.assertTrue(fast["native"]["success"])
        self.assertEqual(report["conditions"][CONDITIONS[1]]["invalid_evidence"], 2)
        self.assertEqual(report["conditions"][CONDITIONS[1]]["completed"], 0)
        self.assertEqual(report["conditions"][CONDITIONS[1]]["all_attempt_reliability"], 0)

    def test_missing_sidecar_is_attempt_level_invalid_evidence(self):
        script = self.benchmark / "scripts/robodojo.sh"
        script.write_text(script.read_text() + '''
if [[ "$OEH_EVAL_CONDITION" == openwam_alpha_oeh_fast ]]; then
  rm "$OEH_EVAL_EVENTS"
fi
''')
        output = self.root / "missing-sidecar"
        report = run_campaign(RoboDojoConfig.load(self.config_path), output)
        self.assertEqual(len(report["attempts"]), 6)
        fast = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[1])
        self.assertEqual(fast["status"], "invalid_evidence")
        self.assertTrue(fast["native"]["valid"])
        self.assertIn("missing required evidence: initial_observation", fast["evidence_issues"])
        self.assertIn("missing required evidence: oeh_receipt", fast["evidence_issues"])
        attempt = output / "attempts" / fast["attempt_id"]
        seal = validate_record(attempt)["seal"]
        self.assertEqual(seal["status"], "invalid_evidence")
        self.assertEqual(seal["evidence_issues"], fast["evidence_issues"])
        validated = subprocess.run([sys.executable, "-m", "oeh_eval.cli", "validate", str(attempt)],
                                   check=True, capture_output=True, text=True)
        cli_row = json.loads(validated.stdout)
        self.assertEqual(cli_row["status"], "invalid_evidence")
        self.assertIn("missing required evidence", cli_row["status_reason"])
        self.assertEqual(report["conditions"][CONDITIONS[0]]["completed"], 2)
        self.assertEqual(report["conditions"][CONDITIONS[2]]["completed"], 2)

    def test_old_completed_seal_with_missing_evidence_is_explicit_in_report(self):
        script = self.benchmark / "scripts/robodojo.sh"
        script.write_text(script.read_text() + '''
if [[ "$OEH_EVAL_CONDITION" == openwam_alpha_oeh_fast ]]; then
  rm "$OEH_EVAL_EVENTS"
fi
''')
        output = self.root / "legacy-evidence"
        report = run_campaign(RoboDojoConfig.load(self.config_path), output)
        fast = next(row for row in report["attempts"] if row["condition"] == CONDITIONS[1])
        seal_path = output / "attempts" / fast["attempt_id"] / "seal.json"
        seal = json.loads(seal_path.read_text())
        seal["status"] = "completed"
        seal.pop("status_reason")
        seal.pop("evidence_issues")
        seal.pop("failure_class")  # a seal written before these two fields existed
        seal.pop("runner_issue")
        seal_path.write_text(json.dumps(seal))
        updated = campaign_report(output)
        fast = next(row for row in updated["attempts"] if row["condition"] == CONDITIONS[1])
        self.assertEqual(fast["sealed_status"], "completed")
        self.assertEqual(fast["status"], "invalid_evidence")
        self.assertIn("missing required evidence", fast["status_reason"])

    def test_missing_native_judgment_remains_unjudged(self):
        old = os.environ.get("FAKE_NO_RESULT")
        os.environ["FAKE_NO_RESULT"] = "1"
        try:
            report = run_campaign(RoboDojoConfig.load(self.config_path), self.root / "unjudged")
        finally:
            if old is None:
                os.environ.pop("FAKE_NO_RESULT", None)
            else:
                os.environ["FAKE_NO_RESULT"] = old
        self.assertEqual(len(report["attempts"]), 6)
        self.assertTrue(all(row["status"] == "unjudged" for row in report["attempts"]))
        self.assertTrue(all("native result missing" in row["status_reason"] for row in report["attempts"]))
        self.assertEqual(report["conditions"][CONDITIONS[0]]["unjudged"], 2)
        self.assertEqual(report["conditions"][CONDITIONS[0]]["native_valid"], 0)

    def test_sealed_campaign_reports_failures_after_all_attempts(self):
        data = json.loads(self.config_path.read_text())
        data["split"] = "sealed"
        self.config_path.write_text(json.dumps(data))
        old = os.environ.get("FAKE_LAYOUT_MISMATCH")
        os.environ["FAKE_LAYOUT_MISMATCH"] = "1"
        try:
            output = self.root / "sealed"
            result = run_campaign(RoboDojoConfig.load(self.config_path), output)
        finally:
            if old is None:
                os.environ.pop("FAKE_LAYOUT_MISMATCH", None)
            else:
                os.environ["FAKE_LAYOUT_MISMATCH"] = old
        self.assertTrue(result["all_attempts_recorded"])
        self.assertFalse(result["comparisons_valid"])
        self.assertTrue((output / "report.json").exists())
        self.assertFalse((output / "progress.json").exists())

    def test_official_view_separates_shared_oeh_adapter_conditions(self):
        config = RoboDojoConfig.load(self.config_path)
        output = self.root / "official"
        run_campaign(config, output)
        summary = run_official_summary(self.benchmark, output)
        self.assertEqual(summary.read_text(), "native summarizer fixture\n")
        for condition in CONDITIONS:
            self.assertTrue((output / "official-view/stack_bowls" / condition).is_dir())


if __name__ == "__main__":
    unittest.main()
