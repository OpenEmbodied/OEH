"""Exercise the installed adapter through XPolicyLab's pinned deployment loop."""

import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from oeh_eval.install import PINNED_OPENWAM_DEPLOY_SHA256, install_direct_adapter, install_oeh_adapter
from oeh_eval.record import observation_bytes, observation_file_sha, observation_files, sha_bytes, sha_file, stored_locations


FIXTURE = Path(__file__).parent / "fixtures/xpolicylab_openwam_deploy.py"
PINNED_SHA256 = PINNED_OPENWAM_DEPLOY_SHA256


class TaskEnv:
    def __init__(self, observation):
        self.observation = observation
        self.actions = []

    def is_episode_end(self):
        return bool(self.actions)

    def get_obs(self):
        return self.observation

    def take_action(self, action):
        self.actions.append(action)


class ModelClient:
    def __init__(self, action):
        self.action = action
        self.calls = []
        self.observations = []

    def call(self, *, func_name, obs=None):
        self.calls.append(func_name)
        if func_name == "update_obs":
            self.observations.append(obs)
        if func_name == "get_action":
            return [self.action]
        # The OEH Model's lease methods, used by the OEH adapter's loop (oeh_policy.deploy).
        if func_name == "before_action":
            return {"action_sha256": "fixture-ticket", "trace_id": "fixture-trace"}
        if func_name == "drain_events":
            return []
        return None


class XPolicyLabBoundaryTest(unittest.TestCase):
    def test_external_xpolicylab_checkout_matches_pinned_deploy(self):
        root = os.environ.get("OEH_EVAL_XPOLICYLAB_ROOT")
        if not root:
            self.skipTest("set OEH_EVAL_XPOLICYLAB_ROOT for upstream source check")
        upstream = Path(root) / "policy/OpenWAM/deploy.py"
        self.assertEqual(sha_file(upstream), PINNED_SHA256)
        self.assertEqual(upstream.read_bytes(), FIXTURE.read_bytes())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        xpl = self.root / "XPolicyLab"
        original = xpl / "policy/OpenWAM"
        (original / "OpenWAM").mkdir(parents=True)
        (xpl / "__init__.py").write_text("")
        (xpl / "policy/__init__.py").write_text("")
        (original / "__init__.py").write_text("")
        self.assertEqual(sha_file(FIXTURE), PINNED_SHA256)
        shutil.copy2(FIXTURE, original / "deploy.py")
        for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "model.py"):
            (original / name).write_text("# deployment fixture\n")
        (original / "deploy.yml").write_text("policy_name: OpenWAM\neval_batch: true\n")
        target = install_direct_adapter(xpl)
        self.assertEqual(target.name, "OEHEvalOpenWAM")
        source = xpl / "policy/ExternalOEH"
        source.mkdir()
        (source / "__init__.py").write_text("")
        for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "model.py"):
            (source / name).write_text("# external policy fixture\n")
        (source / "deploy.yml").write_text("policy_name: ExternalOEH\neval_batch: false\n")
        oeh_target = install_oeh_adapter(xpl, "ExternalOEH")
        self.assertEqual(oeh_target.name, "OEHEvalExternalOEH")
        sys.path.insert(0, str(self.root))
        importlib.invalidate_caches()
        self.adapter = importlib.import_module("XPolicyLab.policy.OEHEvalOpenWAM.deploy")
        self.oeh_adapter = importlib.import_module("XPolicyLab.policy.OEHEvalExternalOEH.deploy")

    def tearDown(self):
        sys.path.remove(str(self.root))
        for name in tuple(sys.modules):
            if name == "XPolicyLab" or name.startswith("XPolicyLab."):
                del sys.modules[name]
        self.temp.cleanup()

    def _observation(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        return {
            "vision": {name: {"color": image, "hidden": "evaluator-only"} for name in
                       ("cam_head", "cam_left_wrist", "cam_right_wrist")},
            # RoboDojo's own types: float32 pose arrays and one-element Python lists for the gripper openings
            "state": {"left_ee_pose": np.ones(7, dtype=np.float32), "left_ee_joint_state": [1.0],
                      "right_ee_pose": np.ones(7, dtype=np.float32), "right_ee_joint_state": [1.0],
                      "object_truth": 42},
            "instruction": "stack bowls", "internal_sim_state": "evaluator-only",
        }

    def test_installed_adapter_delivers_only_permitted_inputs_to_model_call(self):
        action = {"left_ee_pose": np.ones(7), "left_ee_joint_state": np.ones(1),
                  "right_ee_pose": np.ones(7), "right_ee_joint_state": np.ones(1)}
        env = TaskEnv(self._observation())
        model = ModelClient(action)
        event_path = self.root / "events.jsonl"
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(event_path)}):
            self.adapter.eval_one_episode(TASK_ENV=env, model_client=model)

        self.assertEqual(model.calls, ["reset", "update_obs", "get_action"])
        self.assertEqual(len(model.observations), 1)
        seen = model.observations[0]
        self.assertEqual(set(seen), {"vision", "state", "instruction"})
        self.assertEqual(set(seen["state"]), {"left_ee_pose", "left_ee_joint_state",
                                             "right_ee_pose", "right_ee_joint_state"})
        self.assertEqual(set(seen["vision"]["cam_head"]), {"color"})
        np.testing.assert_array_equal(seen["vision"]["cam_head"]["color"],
                                      env.observation["vision"]["cam_head"]["color"])
        self.assertIs(env.actions[0], action)
        rows = [json.loads(line) for line in event_path.read_text().splitlines()]
        # The evidence policy first, the stored slices right after their observation, the retention count at close.
        self.assertEqual([row["kind"] for row in rows],
                         ["evidence_policy", "model_call", "observation", "observation_stored", "model_call",
                          "model_call", "action_proposed", "native_step_completed", "evidence_retention"])
        files = observation_files(rows[2]["payload"], stored_locations(rows))
        self.assertEqual(len(files), 7)
        # Three camera frames as lossless PNG (their sha256 stays the array's .npy identity), four state arrays .npy.
        self.assertEqual(sorted(file.get("format", "npy") for file in files), ["npy"] * 4 + ["png"] * 3)
        for file in files:
            self.assertTrue(file["stored"])
            self.assertEqual(sha_bytes(observation_bytes(self.root, file)), observation_file_sha(file))

    def test_eval_client_reports_its_launch_and_refuses_another_step_limit(self):
        env = TaskEnv(self._observation())
        env.step_lim = 1000
        env.num_envs = 1      # RoboDojo forces one env under eval_batch: false even when argv says --num_envs 10
        model = ModelClient({})
        argv = ["src/eval_client/main.py", "--task_name", "stack_bowls", "--env_cfg_type", "arx_x5",
                "--num_envs", "10", "--seed", "0", "--port", "4242"]
        expected = {"task_name": "stack_bowls", "env_cfg_type": "arx_x5", "num_envs": 1, "seed": 0,
                    "step_lim": 900}
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(self.root / "events.jsonl"),
                                     "OEH_EVAL_EXPECTED_RUNTIME": json.dumps(expected)}), \
                patch.object(sys, "argv", argv):
            with self.assertRaisesRegex(RuntimeError, "step_lim: ran 1000, frozen 900"):
                self.adapter.eval_one_episode(TASK_ENV=env, model_client=model)
        self.assertEqual(model.calls, [])
        report = json.loads((self.root / "runtime-config-env.json").read_text())
        self.assertEqual(report["effective"], {**expected, "step_lim": 1000, "argv_num_envs": 10})
        self.assertEqual(report["argv"], argv)

    def test_direct_model_reports_the_arguments_openwam_receives(self):
        (self.root / "XPolicyLab/policy/OpenWAM/model.py").write_text(
            "class Model:\n    def __init__(self, model_cfg):\n        self.model_cfg = model_cfg\n")
        module = importlib.import_module("XPolicyLab.policy.OEHEvalOpenWAM.model")
        model_cfg = {"ckpt_dir": "/ckpt", "replan_steps": None, "seed": 0, "port": 4242}
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(self.root / "events.jsonl")}):
            model = module.Model(model_cfg)
        self.assertIs(model.model_cfg, model_cfg)
        report = json.loads((self.root / "runtime-config-policy.json").read_text())
        self.assertEqual(report["constructor_args"], model_cfg)

    def test_state_types_pass_through_but_hash_canonically(self):
        from oeh_eval.direct_bridge import BridgeLog
        seen = []
        for variant in ("robodojo_lists", "gateway_arrays"):
            obs = self._observation()
            if variant == "gateway_arrays":
                obs["state"] = {k: np.asarray(v, dtype=np.float64) for k, v in obs["state"].items() if k != "object_truth"}
            (self.root / variant).mkdir()
            log = BridgeLog(self.root / variant / "events.jsonl", {"vision", "state", "instruction"})
            projected = log.observation(obs)
            rows = [json.loads(line) for line in (self.root / variant / "events.jsonl").read_text().splitlines()]
            observation = next(row for row in rows if row["kind"] == "observation")
            seen.append((projected["state"]["left_ee_joint_state"], observation["payload"]["sha256"]))
        self.assertEqual(seen[0][0], [1.0])                       # the policy gets RoboDojo's list unchanged
        self.assertIsInstance(seen[1][0], np.ndarray)             # and the gateway's array unchanged
        self.assertEqual(seen[0][1], seen[1][1])                  # same fingerprint for the same observation

    def test_malformed_state_is_rejected(self):
        from oeh_eval.direct_bridge import BridgeLog
        obs = self._observation()
        obs["state"]["left_ee_joint_state"] = ["open"]
        (self.root / "bad").mkdir()
        with self.assertRaisesRegex(ValueError, "left_ee_joint_state must be numeric"):
            BridgeLog(self.root / "bad/events.jsonl", {"vision", "state", "instruction"}).observation(obs)
        obs = self._observation()
        obs["state"]["right_ee_pose"] = np.ones(6)
        (self.root / "bad2").mkdir()
        with self.assertRaisesRegex(ValueError, "right_ee_pose must be a finite numeric state of shape"):
            BridgeLog(self.root / "bad2/events.jsonl", {"vision", "state", "instruction"}).observation(obs)

    def test_privileged_field_is_rejected_before_model_update(self):
        observation = self._observation()
        observation["reward"] = 1
        env = TaskEnv(observation)
        model = ModelClient({"left_ee_pose": [0]})
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(self.root / "events.jsonl")}):
            with self.assertRaisesRegex(ValueError, "evaluator-only"):
                self.adapter.eval_one_episode(TASK_ENV=env, model_client=model)
        self.assertEqual(model.calls, ["reset"])
        self.assertEqual(model.observations, [])
        self.assertEqual(env.actions, [])

    def test_oeh_entrypoint_delivers_only_permitted_inputs_to_model_client(self):
        action = {"left_ee_pose": np.ones(7), "left_ee_joint_state": np.ones(1),
                  "right_ee_pose": np.ones(7), "right_ee_joint_state": np.ones(1)}
        env = TaskEnv(self._observation())
        model = ModelClient(action)
        event_path = self.root / "oeh-events.jsonl"
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(event_path),
                                  "OEH_EVAL_PERMITTED_OBSERVATIONS": "vision,state,instruction"}):
            self.oeh_adapter.eval_one_episode(TASK_ENV=env, model_client=model)
        # The OEH loop authorizes and acknowledges the native step, then closes and drains the episode.
        self.assertEqual(model.calls, ["reset", "update_obs", "get_action", "before_action", "after_action",
                                       "close_episode", "drain_events"])
        self.assertEqual(set(model.observations[0]), {"vision", "state", "instruction"})
        self.assertEqual(set(model.observations[0]["state"]),
                         {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"})
        self.assertEqual(set(model.observations[0]["vision"]["cam_head"]), {"color"})
        self.assertIs(env.actions[0], action)
        kinds = [json.loads(line)["kind"] for line in event_path.read_text().splitlines()]
        # official_episode_ended: the gateway's own row once the official loop ended (harness audit ATTR-1).
        self.assertEqual(kinds, ["evidence_policy", "model_call", "observation", "observation_stored", "model_call",
                                 "model_call", "native_action_submitted", "official_episode_ended",
                                 "evidence_retention"])

    def test_oeh_entrypoint_blocks_evaluator_state_before_model_client(self):
        # The OEH loop's native gateway projects the observation before the recording boundary sees it:
        # evaluator-only fields never reach the model client or the record.
        observation = self._observation()
        observation["reward"] = 1
        env = TaskEnv(observation)
        model = ModelClient({"left_ee_pose": [0]})
        event_path = self.root / "oeh-events.jsonl"
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(event_path)}):
            self.oeh_adapter.eval_one_episode(TASK_ENV=env, model_client=model)
        self.assertEqual(len(model.observations), 1)
        self.assertNotIn("reward", model.observations[0])
        self.assertNotIn("object_truth", model.observations[0]["state"])
        self.assertNotIn("hidden", model.observations[0]["vision"]["cam_head"])
        recorded = json.dumps([json.loads(line) for line in event_path.read_text().splitlines()])
        self.assertNotIn("reward", recorded)
        self.assertNotIn("evaluator-only", recorded)

    def test_oeh_entrypoint_rejects_nested_privileged_state_before_model_client(self):
        observation = self._observation()
        observation["state"]["left_ee_pose"] = {"pose": np.ones(7), "reward": 1}
        env = TaskEnv(observation)
        model = ModelClient({"left_ee_pose": [0]})
        with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(self.root / "oeh-events.jsonl")}):
            with self.assertRaisesRegex(ValueError, "invalid robot state left_ee_pose"):
                self.oeh_adapter.eval_one_episode(TASK_ENV=env, model_client=model)
        self.assertEqual(model.observations, [])
        self.assertEqual(env.actions, [])


if __name__ == "__main__":
    unittest.main()
