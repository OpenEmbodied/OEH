"""Input isolation and failure boundaries, without importing model runtimes."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "pi05_probe", Path(__file__).resolve().parents[1] / "experiments/harness-vla/pi05_probe.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class Pi05ProbeTests(unittest.TestCase):
    def test_vendored_source_revision_is_labeled_as_enclosing_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            repository = Path(folder).resolve()
            source = repository / "policy/Pi_05/openpi"
            source.mkdir(parents=True)
            with patch.object(probe, "command_output", side_effect=[str(repository), "parent-commit", ""]):
                identity = probe.source_identity(source)
            self.assertEqual(identity["source_path_in_repository"], "policy/Pi_05/openpi")
            self.assertFalse(identity["independent_openpi_revision"])
            self.assertEqual(identity["git_head_scope"], "enclosing_repository")

    def test_recorded_input_excludes_oracle_and_object_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "observation.npz"
            arrays = {cam: np.arange(36, dtype=np.uint8).reshape(3, 4, 3) for cam in probe.CAMERAS}
            np.savez(path, **arrays, states=np.zeros(14, np.float32), instruction="Lift the cup.",
                     success=np.array(True), privileged=np.array({"hidden": 1}, dtype=object))
            observation, metadata = probe.observation_input(path, synthetic=False, prompt="ignored")
            self.assertEqual(set(observation), {"state", "images", "prompt"})
            self.assertEqual(metadata["excluded_source_fields"], ["privileged", "success"])
            self.assertEqual(observation["prompt"], "Lift the cup.")
            np.testing.assert_array_equal(observation["images"][probe.CAMERAS[0]], arrays[probe.CAMERAS[0]].transpose(2, 0, 1))

    def test_invalid_state_and_image_rejected_without_silent_conversion(self):
        for bad_state, bad_image in [
            (np.zeros(13, np.float32), np.zeros((4, 4, 3), np.uint8)),
            (np.full(14, np.nan, np.float32), np.zeros((4, 4, 3), np.uint8)),
            (np.zeros(14, np.float32), np.zeros((4, 4, 3), np.float32)),
        ]:
            with self.subTest(shape=bad_state.shape, image_dtype=bad_image.dtype):
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "observation.npz"
                    np.savez(path, **{cam: bad_image for cam in probe.CAMERAS},
                             state=bad_state, instruction="Lift the cup.")
                    with self.assertRaises(ValueError):
                        probe.observation_input(path, synthetic=False, prompt="ignored")

    def test_checkpoint_hash_detects_weight_or_normalizer_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "params").mkdir()
            (root / "params/weights").write_bytes(b"weights")
            (root / "assets/arx_x5_sim").mkdir(parents=True)
            norm = root / "assets/arx_x5_sim/norm_stats.json"
            norm.write_text("{}")
            before = probe.checkpoint_identity(root, "arx_x5_sim")
            norm.write_text('{"changed": true}')
            after = probe.checkpoint_identity(root, "arx_x5_sim")
            self.assertNotEqual(before["checkpoint_sha256"], after["checkpoint_sha256"])
            self.assertNotEqual(before["normalizer_sha256"], after["normalizer_sha256"])
            norm.unlink()
            with self.assertRaises(ValueError):
                probe.checkpoint_identity(root, "arx_x5_sim")

    def test_gpu_busy_is_rejected_before_model_import(self):
        with patch.object(probe, "command_output", side_effect=[
            "GPU-test, NVIDIA H100, 9000, 81559, 0, 580.65", "GPU-test, 1234, 9000",
        ]):
            with self.assertRaisesRegex(RuntimeError, "no longer idle"):
                probe.gpu_snapshot("GPU-test", require_idle=True)

    def test_synthetic_is_explicit_and_serialization_has_no_extra_fields(self):
        obs, metadata = probe.observation_input(None, synthetic=True, prompt="Test input.")
        self.assertEqual(metadata["kind"], "SYNTHETIC")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.npz"
            probe.save_input(path, obs)
            with np.load(path, allow_pickle=False) as result:
                self.assertEqual(set(result.files), {*probe.CAMERAS, "state", "instruction"})


if __name__ == "__main__":
    unittest.main()
