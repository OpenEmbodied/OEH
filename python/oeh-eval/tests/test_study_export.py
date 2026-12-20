"""Sealed attempts become oeh.trajectory.v1 archives: recorded through the real policy-boundary code, then converted."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from oeh_eval.campaign import _import_sidecar
from oeh_eval.contracts import ActionContract, AttemptPlan, ConditionSpec, NativeOutcome, PolicyEntry, ScenarioSpec
from oeh_eval.direct_bridge import CAMERAS, BridgeLog
from oeh_eval.record import EpisodeRecorder, encoded, sha_bytes
from oeh_eval.study_export import ROBODOJO_CONTROL_DT_S, convert_attempt
from oeh_vla.trajectory import load_array, validate_episode

STEPS = 4


def pose(x: float) -> list[float]:
    return [x, 0.1, 0.9, 1.0, 0.0, 0.0, 0.0]  # xyz + unit wxyz


def observation(step: int, rng) -> dict:
    return {"vision": {camera: {"color": rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)} for camera in CAMERAS},
            "state": {"left_ee_pose": np.array(pose(0.1 * step)), "left_ee_joint_state": [0.5],
                      "right_ee_pose": np.array(pose(-0.1 * step)), "right_ee_joint_state": [1.0]},
            "instruction": "build a tower of three blocks"}


def action(step: int) -> list[float]:
    return pose(0.1 * step + 0.05) + [0.4] + pose(-0.1 * step - 0.05) + [1.0]


REAL_STEP_NS, NOOP_STEP_NS = 200_000_000, 200_000  # a rendered physics step vs one RoboDojo skips


def sealed_attempt(root: Path, *, oeh: bool, clamp_step: int | None = None, status: str = "completed",
                   step_limit: int | None = None, noop_tail: int = 0) -> Path:
    """One RoboDojo attempt recorded the way the direct bridge (or the OEH gateway) records it, then sealed.

    ``step_limit`` goes into the frozen budgets; the last ``noop_tail`` steps take a skipped step's time."""
    rng = np.random.default_rng(7)
    attempt = root / ("oeheval-build_tower-0-" + ("openwam_oeh_fast" if oeh else "openwam_direct"))
    scenario = ScenarioSpec("robodojo", "build_tower", 0, {"method": "RoboDojo native reset", "eval_seed": 0,
                                                          "panel_case": "build_tower__standard__g0__l3",
                                                          "layout_id": 3},
                            ("vision", "state", "instruction"),
                            ActionContract("ee", ("left_ee_pose",), "world", "m", {"parity_atol": 1e-5}, 32),
                            {"wall_seconds": 3600, **({"native_step_limit": step_limit} if step_limit else {})},
                            ("native terminal",), {})
    policy = PolicyEntry("oeh" if oeh else "openwam_direct", root, "openwam", "ckpt", "RoboDojo",
                         endpoint="uds://fixture" if oeh else None)
    requirements = ("native_result",)
    condition = ConditionSpec("openwam_oeh_fast" if oeh else "openwam_direct", "fixture arm", policy,
                              {"model_id": "OpenWAM-Alpha-Sim-RoboDojo", "checkpoint_sha256": "c" * 64,
                               "normalization_sha256": "d" * 64}, {"action_type": "ee"}, {"wall_seconds": 3600},
                              {"concurrency": 1}, evidence_requirements=requirements)
    recorder = EpisodeRecorder(AttemptPlan(attempt.name, "development", scenario, condition, attempt), {"f": 1})
    log = BridgeLog(attempt / "policy-events.jsonl")
    runtime = []
    for step in range(STEPS):
        log.observation(observation(step, rng))
        log.append("model_call", {"method": "update_obs", "duration_ms": 1.0, "response_sha256": None})
        native = action(step)
        if not oeh:
            log.action(native)
            log.append("native_step_completed", {"duration_ns": NOOP_STEP_NS if step >= STEPS - noop_tail
                                                 else REAL_STEP_NS, "action_index": step})
            continue
        proposed = list(native)
        if step == clamp_step:
            native[7] = 0.0  # the admission clamps the gripper command
        trace = f"t{step}"
        runtime += [("action_proposed", {"index": step, "action": proposed, "sha256": sha_bytes(encoded(proposed))}),
                    ("oeh_admission", {"trace_id": trace, "action_index": step,
                                       "verdict": "clamp" if step == clamp_step else "allow",
                                       "proposed_action_sha256": sha_bytes(encoded(proposed))}),
                    ("oeh_receipt", {"trace_id": trace, "executed_action_sha256": sha_bytes(encoded(native))}),
                    ("action_executed", {"trace_id": trace, "action": native, "sha256": sha_bytes(encoded(native))})]
        log.append("native_action_submitted", {"action": native, "sha256": sha_bytes(encoded(native)),
                                               "trace_id": trace})
    for kind, payload in runtime:  # the gateway's drain appends the runtime's events after the steps
        log.append(kind, payload)
    log.writers.shutdown()
    _import_sidecar(recorder, attempt / "policy-events.jsonl")
    result = attempt / "fixture-result.json"
    result.write_text(json.dumps({"success": True}))
    recorder.attach("native_result", result)
    if status == "completed":
        recorder.seal(NativeOutcome(True, True, True, 0.75, "3", result), "completed")
    else:
        recorder.seal(NativeOutcome(False, False, None, None, None, None, "wall-clock timeout"), "aborted",
                      status_reason="wall-clock timeout", failure_class="policy")
    return attempt


IDENTITY = {"study_id": "fixture", "card_sha256": "e" * 64, "lock_sha256": "f" * 64, "checkout": {"head": "0" * 40}}


class ConvertTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def records(self, archive: Path) -> list[dict]:
        return [json.loads(line) for line in (archive / "records.jsonl").read_text().splitlines()]

    def test_a_direct_attempt_converts_losslessly_with_its_identity_and_outcome(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=False)
        archive = self.tmp / "archive"
        summary = convert_attempt(attempt, archive, identity=IDENTITY)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["counts"]["observations"], STEPS)
        self.assertEqual(summary["counts"]["transitions"], STEPS - 1)  # the last step has no post observation
        validate_episode(archive)
        manifest = json.loads((archive / "manifest.json").read_text())
        metadata = manifest["metadata"]
        self.assertEqual((metadata["task"], metadata["seed"], metadata["reset"]["layout_id"]), ("build_tower", 0, 3))
        self.assertEqual(metadata["model"]["id"], "OpenWAM-Alpha-Sim-RoboDojo")
        self.assertEqual(metadata["source"]["study_id"], "fixture")
        self.assertFalse(metadata["training_eligible"])
        self.assertEqual(metadata["sim_time_source"], "not recorded by the eval")
        self.assertEqual(manifest["native_outcome"]["success"], True)
        self.assertEqual(manifest["native_outcome"]["score"], 0.75)
        records = self.records(archive)
        observations = [r for r in records if r["type"] == "observation"]
        self.assertTrue(all(r["sim_time_s"] is None for r in observations))
        # Pixels and state survive exactly; cam_head is the archive's cam_high.
        rng = np.random.default_rng(7)
        first = observation(0, rng)
        self.assertTrue(np.array_equal(load_array(archive, observations[0]["cameras"]["cam_high"]),
                                       first["vision"]["cam_head"]["color"]))
        state = load_array(archive, observations[0]["state"])
        self.assertEqual(state.shape, (16,))
        self.assertEqual(state.tolist(), pose(0.0) + [0.5] + pose(0.0) + [1.0])
        self.assertEqual(set(observations[0]["extra_state"]), {"left_ee_poses", "right_ee_poses",
                                                               "left_ee_joint_states", "right_ee_joint_states"})
        transitions = [r for r in records if r["type"] == "transition"]
        self.assertEqual(load_array(archive, transitions[1]["executed_action"]).tolist(), action(1))
        events = [r["event_type"] for r in records if r["type"] == "event"]
        self.assertIn("final_step_without_post_observation", events)
        self.assertIn("model_call", events)

    def test_an_oeh_attempt_pairs_steps_with_their_admission_and_records_a_clamp(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=True, clamp_step=1)
        archive = self.tmp / "archive"
        summary = convert_attempt(attempt, archive, identity=IDENTITY)
        self.assertEqual(summary["counts"]["transitions"], STEPS - 1)
        transitions = [r for r in self.records(archive) if r["type"] == "transition"]
        clamped = transitions[1]
        self.assertEqual(clamped["metadata"]["action_transform"]["verdict"], "clamp")
        self.assertEqual(load_array(archive, clamped["proposed_action"]).tolist(), action(1))
        executed = load_array(archive, clamped["executed_action"]).tolist()
        self.assertEqual(executed[7], 0.0)
        self.assertNotIn("action_transform", transitions[0]["metadata"])

    def test_an_aborted_attempt_is_archived_as_aborted_with_unknown_outcome(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=False, status="aborted")
        archive = self.tmp / "archive"
        summary = convert_attempt(attempt, archive, identity=IDENTITY)
        self.assertEqual(summary["status"], "aborted")
        self.assertIsNone(summary["native_outcome"]["success"])

    def test_openwam_declarations_derive_fixed_step_timing_and_name_what_is_declared(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=False)
        archive = self.tmp / "archive"
        convert_attempt(attempt, archive, identity=IDENTITY, training_reason="fixture selection",
                        declare_fixed_step_timing=True, openwam_declarations=True)
        manifest = json.loads((archive / "manifest.json").read_text())
        metadata = manifest["metadata"]
        self.assertTrue(metadata["training_eligible"])
        self.assertIn("declared", metadata["eef_calibration_source"])
        self.assertIn("derived", metadata["sim_time_source"])
        times = [r["sim_time_s"] for r in self.records(archive) if r["type"] == "observation"]
        self.assertEqual(times, [k * ROBODOJO_CONTROL_DT_S for k in range(STEPS)])
        if importlib.util.find_spec("h5py") is None:
            self.skipTest("h5py is not installed: the HDF5 write itself is not exercised here")
        from oeh_vla.openwam_export import export_robodojo_episode
        written = export_robodojo_episode(archive, self.tmp / "openwam", episode_name="fixture",
                                          selection_reason="fixture selection")
        self.assertTrue(written.is_file())

    def test_steps_past_the_step_limit_become_events_not_transitions(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=False, step_limit=2)
        archive = self.tmp / "archive"
        summary = convert_attempt(attempt, archive, identity=IDENTITY)
        self.assertEqual((summary["observations"], summary["counts"]["transitions"]), (3, 2))
        metadata = json.loads((archive / "manifest.json").read_text())["metadata"]
        self.assertEqual({k: metadata["native_steps"][k] for k in ("steps_submitted", "steps_kept",
                                                                   "dropped_after_step_limit")}, {"steps_submitted": STEPS,
                                                                                                "steps_kept": 2,
                                                                                                "dropped_after_step_limit": 2})
        events = [r["event_type"] for r in self.records(archive) if r["type"] == "event"]
        self.assertIn("action_proposed_after_last_executed_step", events)
        transitions = [r for r in self.records(archive) if r["type"] == "transition"]
        self.assertEqual([t["metadata"]["native_step_index"] for t in transitions], [0, 1])
        self.assertEqual(transitions[0]["metadata"]["step_duration_ns"], REAL_STEP_NS)

    def test_a_timed_noop_tail_of_the_direct_arm_is_left_out(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=False, noop_tail=2)
        summary = convert_attempt(attempt, self.tmp / "archive", identity=IDENTITY)
        self.assertEqual(summary["counts"]["transitions"], STEPS - 2)
        metadata = json.loads((self.tmp / "archive" / "manifest.json").read_text())["metadata"]
        self.assertEqual(metadata["native_steps"]["dropped_noop_tail"], 2)
        self.assertIn("inferred from timing", metadata["native_steps"]["rule"])

    def test_a_tampered_attempt_is_refused(self):
        attempt = sealed_attempt(self.tmp / "attempts", oeh=False)
        pack = attempt / "policy-observations" / "observations.pack"
        data = bytearray(pack.read_bytes())
        data[-1] ^= 0xFF
        pack.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            convert_attempt(attempt, self.tmp / "archive", identity=IDENTITY)


if __name__ == "__main__":
    unittest.main()
