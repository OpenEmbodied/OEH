"""Structural fixtures only: generated values are not real simulation evidence."""

import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from oeh_vla.openwam_export import EEF_FRAME_CONTRACT, export_robodojo_episode, required_sim_calibration
from oeh_vla.trajectory import CAMERAS, EpisodeWriter, validate_episode


def make_export_fixture(path, *, changes=None, extra=True, sim_time=0.04, success=True, eef_metadata=True):
    # Deliberately exercises the positive validator branch. This is TEST DATA;
    # caller-facing fixture generators must use data_kind=synthetic instead.
    metadata = dict(episode_id="export-unit-test", task="build_tower", seed=0,
                    reset={"epoch": 1}, model={"id": "unit-test"},
                    source={"kind": "unit-test-only", "revision": "not-a-rollout"},
                    action_space={"id": "joint14", "dimension": 14},
                    data_kind="simulation", training_eligible=True, embodiment="arx_x5",
                    eef_frame_contract=EEF_FRAME_CONTRACT, eef_calibration=required_sim_calibration(),
                    gripper_convention="zero_closed_one_open", control_dt_s=0.04,
                    gripper_source="native_observation_prev_control",
                    instruction="test fixture, not training data")
    metadata.update(changes or {})
    with EpisodeWriter(path, metadata) as writer:
        for index in range(2):
            extras = {"left_ee_poses": np.asarray([-0.2 + 0.01 * index, -0.3, 0.9, 1., 0., 0., 0.]),
                      "right_ee_poses": np.asarray([0.2, -0.3, 0.9, 1., 0., 0., 0.]),
                      "left_ee_joint_states": np.asarray([0.5]),
                      "right_ee_joint_states": np.asarray([1.0])} if extra else {}
            image = np.zeros((4, 6, 3), np.uint8)
            image[:, :, 0] = 217
            image[:, :, 1] = 33 + index
            image[:, :, 2] = 7
            writer.append_observation(observation_seq=index, state=np.zeros(14),
                                      cameras={key: image for key in CAMERAS}, timestamp_ns=100 + index * 10,
                                      sim_time_s=index * sim_time, extra_state=extras,
                                      metadata={"eef_measurement": "achieved", "eef_timestamp_ns": 100 + index * 10,
                                                "gripper_measurement": "commanded" if metadata["gripper_source"] == "native_observation_prev_control" else "measured"} if eef_metadata else {})
        writer.append_transition(pre_seq=0, post_seq=1, proposed_action=np.zeros(14),
                                 executed_action=np.zeros(14), timestamp_ns=105)
        writer.finalize(native_outcome={"success": success, "provenance": "unit test, not a native evaluator run"})


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "archive"

    def export(self, **kwargs):
        return export_robodojo_episode(self.archive, self.root / "dataset", episode_name="fixture", selection_reason="unit test only", **kwargs)

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_hdf5_layout_and_exact_reader_channel_round_trip(self):
        import cv2
        import h5py
        make_export_fixture(self.archive)
        destination = self.export()
        self.assertEqual(destination.relative_to(self.root / "dataset").as_posix(), "build_tower/arx_x5/data/episode_fixture.hdf5")
        with h5py.File(destination, "r") as episode:
            self.assertEqual(episode["state/left_ee_poses"].shape, (2, 7))
            self.assertEqual(episode["state/right_ee_joint_states"].shape, (2, 1))
            self.assertEqual(episode["instruction"].shape, ())
            rgb = cv2.imdecode(episode["vision/cam_head/colors"][1], cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(rgb[0, 0], [217, 34, 7])
            self.assertEqual(episode["vision/cam_head/colors"][0].tobytes()[:8], b"\x89PNG\r\n\x1a\n")
        provenance = json.loads(destination.with_suffix(".provenance.json").read_text())
        self.assertFalse(provenance["openwam_loader_validated"])
        self.assertIn("achieved next EEF", provenance["action_semantics"])
        with self.assertRaises(FileExistsError):
            self.export()

    def test_synthetic_excluded_before_optional_dependencies(self):
        make_export_fixture(self.archive, changes={"data_kind": "synthetic", "training_eligible": False})
        with self.assertRaisesRegex(ValueError, "synthetic"):
            self.export()

    def test_missing_eef_never_invented_from_joint_targets(self):
        make_export_fixture(self.archive, extra=False)
        with self.assertRaisesRegex(ValueError, "missing achieved EEF"):
            self.export()

    def test_targets_cannot_be_mislabeled_as_achieved(self):
        make_export_fixture(self.archive, eef_metadata=False)
        with self.assertRaisesRegex(ValueError, "marked achieved"):
            self.export()

    def test_irregular_observation_gaps_require_explicit_future_resampling(self):
        make_export_fixture(self.archive, sim_time=0.08)
        with self.assertRaisesRegex(ValueError, "irregular"):
            self.export()

    def test_wrong_calibration_is_refused(self):
        calibration = required_sim_calibration()
        calibration["arms"]["left"]["base_pos_relative_to_env_origin"][0] = 0.0
        make_export_fixture(self.archive, changes={"eef_calibration": calibration})
        with self.assertRaisesRegex(ValueError, "calibration differs"):
            self.export()

    def test_unknown_outcome_is_refused(self):
        make_export_fixture(self.archive, success=None)
        with self.assertRaisesRegex(ValueError, "native success"):
            self.export()

    def test_failure_selection_requires_boolean(self):
        make_export_fixture(self.archive, success=False)
        with self.assertRaisesRegex(ValueError, "explicit boolean"):
            self.export(allow_failure="false")

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_measured_gripper_is_an_explicit_label_variant(self):
        make_export_fixture(self.archive, changes={"gripper_source": "measured_joint_opening"})
        with self.assertRaisesRegex(ValueError, "gripper_source"):
            self.export()
        destination = self.export(gripper_source="measured_joint_opening")
        provenance = json.loads(destination.with_suffix(".provenance.json").read_text())
        self.assertTrue(provenance["gripper_label_variant"])

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_export_never_changes_source_archive(self):
        make_export_fixture(self.archive)
        with self.assertRaisesRegex(ValueError, "outside the sealed"):
            export_robodojo_episode(self.archive, self.archive / "exports", episode_name="x", selection_reason="test")
        self.assertEqual(validate_episode(self.archive)["status"], "completed")

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_provenance_failure_never_publishes_training_episode(self):
        make_export_fixture(self.archive)
        with patch("oeh_vla.openwam_export.os.link", side_effect=OSError("injected provenance publish failure")):
            with self.assertRaisesRegex(OSError, "injected"):
                self.export()
        self.assertFalse(list((self.root / "dataset").rglob("episode_*.hdf5")))
        self.assertTrue(self.export().is_file())

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_float32_calibration_and_equivalent_quaternion_sign(self):
        calibration = required_sim_calibration()
        for arm in calibration["arms"].values():
            arm["base_pos_relative_to_env_origin"] = np.asarray(arm["base_pos_relative_to_env_origin"], dtype=np.float32).tolist()
            arm["base_quat_wxyz"] = (-np.asarray(arm["base_quat_wxyz"], dtype=np.float32)).tolist()
        make_export_fixture(self.archive, changes={"eef_calibration": calibration})
        self.assertTrue(self.export().is_file())

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_opt_in_reframe_preserves_base_relative_pose_and_grippers(self):
        import h5py
        actual = required_sim_calibration()
        actual["arms"]["left"]["base_pos_relative_to_env_origin"] = [-0.32, -0.42, 0.768]
        actual["arms"]["left"]["base_quat_wxyz"] = [np.cos(.31/2), np.sin(.31/2), 0, 0]
        angle = np.pi / 2 + 0.00030194
        actual["arms"]["right"]["base_quat_wxyz"] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
        make_export_fixture(self.archive, changes={"eef_calibration": actual})
        with self.assertRaisesRegex(ValueError, "calibration differs"):
            self.export()
        destination = self.export(reframe_to_pinned_calibration=True)
        # Independent quaternion-vector rotation, comparing full pose in each
        # robot base rather than merely mirroring the export's Hamilton product.
        def rotation(q):
            q = np.asarray(q, dtype=float)
            q /= np.linalg.norm(q)
            axes = np.eye(3)
            rotated = axes + 2*q[0]*np.cross(q[1:], axes) + 2*np.cross(q[1:], np.cross(q[1:], axes))
            return rotated.T
        target = required_sim_calibration()
        with h5py.File(destination, "r") as handle:
            for arm in ("left", "right"):
                before = np.load(self.archive / f"arrays/obs-0-extra-{arm}_ee_poses.npy")
                after = handle[f"state/{arm}_ee_poses"][0]
                source_base = actual["arms"][arm]
                target_base = target["arms"][arm]
                rs = rotation(source_base["base_quat_wxyz"])
                rt = rotation(target_base["base_quat_wxyz"])
                np.testing.assert_allclose(rs.T @ (before[:3] - source_base["base_pos_relative_to_env_origin"]),
                                           rt.T @ (after[:3] - target_base["base_pos_relative_to_env_origin"]), atol=1e-12)
                np.testing.assert_allclose(rs.T @ rotation(before[3:]), rt.T @ rotation(after[3:]), atol=1e-12)
                np.testing.assert_array_equal(handle[f"state/{arm}_ee_joint_states"][0],
                                              np.load(self.archive / f"arrays/obs-0-extra-{arm}_ee_joint_states.npy"))
        evidence = json.loads(destination.with_suffix(".provenance.json").read_text())["reframe"]
        self.assertTrue(evidence["enabled"])
        self.assertEqual(evidence["source_calibration"], actual)
        self.assertGreater(evidence["arms"]["left"]["max_position_change_m"], 0)
        self.assertAlmostEqual(evidence["arms"]["right"]["max_orientation_change_rad"], 0.00030194, places=7)
        self.assertEqual(validate_episode(self.archive)["status"], "completed")

    def test_reframe_never_bypasses_missing_or_wrong_source_contract(self):
        make_export_fixture(self.archive, changes={"eef_frame_contract": "unknown"})
        with self.assertRaisesRegex(ValueError, "source-frame"):
            self.export(reframe_to_pinned_calibration=True)

    def test_reframe_rejects_nonunit_source_quaternion(self):
        calibration = required_sim_calibration()
        calibration["arms"]["left"]["base_quat_wxyz"] = [2., 0, 0, 0]
        make_export_fixture(self.archive, changes={"eef_calibration": calibration})
        with self.assertRaisesRegex(ValueError, "unit wxyz"):
            self.export(reframe_to_pinned_calibration=True)

    @unittest.skipUnless(importlib.util.find_spec("h5py") and importlib.util.find_spec("cv2"), "optional h5py/OpenCV unavailable")
    def test_failure_requires_explicit_selection(self):
        make_export_fixture(self.archive, success=False)
        with self.assertRaisesRegex(ValueError, "allow_failure"):
            self.export()
        self.assertTrue(self.export(allow_failure=True).is_file())


if __name__ == "__main__":
    unittest.main()
