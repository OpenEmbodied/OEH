import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from oeh_vla.trajectory import CAMERAS, EpisodeWriter, load_array, validate_episode


def archive_metadata(**updates):
    result = dict(episode_id="fixture-0", task="build_tower", seed=0,
                  reset={"epoch": 1, "layout": "fixture"}, model={"id": "fixture-policy"},
                  source={"kind": "unit_test", "revision": "test-only"},
                  action_space={"id": "arx-joint14-v1", "dimension": 14},
                  data_kind="synthetic", training_eligible=False)
    result.update(updates)
    return result


def observation(writer, seq, **updates):
    values = dict(observation_seq=seq, state=np.arange(14, dtype=np.float32),
                  cameras={key: np.full((2, 4, 3), seq, np.uint8) for key in CAMERAS},
                  timestamp_ns=100 + seq * 10, sim_time_s=seq * 0.04)
    values.update(updates)
    return writer.append_observation(**values)


def proposal(writer, **updates):
    value = dict(episode_id="fixture-0", epoch=1, observation_seq=0, chunk_seq=0,
                 action_space_id="arx-joint14-v1", model_id="fixture-policy",
                 deadline_monotonic_s=10.0, actions=np.zeros((2, 14), np.float32), execute_prefix=2)
    value.update(updates)
    return writer.append_proposal(value)


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "episode"

    def test_round_trip_preserves_values_dtype_full_chunk_and_terminal_frame(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            observation(writer, 0)
            identity = proposal(writer)
            observation(writer, 1)
            writer.append_transition(pre_seq=0, post_seq=1,
                                     proposed_action=np.zeros(14, np.float32),
                                     executed_action=np.zeros(14, np.float64), timestamp_ns=105,
                                     proposal_id=identity, action_index=0)
            summary = writer.finalize(native_outcome={"success": None, "provenance": "fixture has no evaluator"})
        self.assertEqual(summary["counts"], {"observations": 2, "proposals": 1, "transitions": 1, "events": 0})
        self.assertFalse(summary["training_eligible"])
        records = [json.loads(line) for line in (self.path / "records.jsonl").read_text().splitlines()]
        self.assertEqual(load_array(self.path, records[1]["actions"]).shape, (2, 14))
        self.assertEqual(load_array(self.path, records[0]["state"]).dtype, np.float32)
        self.assertEqual(load_array(self.path, records[-1]["executed_action"]).dtype, np.float64)
        np.testing.assert_array_equal(load_array(self.path, records[2]["cameras"]["cam_high"]), np.ones((2, 4, 3), np.uint8))

    def test_exception_is_retained_as_unknown_aborted_episode(self):
        with self.assertRaisesRegex(RuntimeError, "lost connection"):
            with EpisodeWriter(self.path, archive_metadata()) as writer:
                observation(writer, 0)
                raise RuntimeError("lost connection")
        summary = validate_episode(self.path)
        self.assertEqual(summary["status"], "aborted")
        self.assertIsNone(summary["native_outcome"]["success"])
        self.assertIn("lost connection", (self.path / "manifest.json").read_text())

    def test_incomplete_archive_requires_explicit_recovery_mode(self):
        writer = EpisodeWriter(self.path, archive_metadata())
        observation(writer, 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_episode(self.path)
        self.assertEqual(validate_episode(self.path, allow_incomplete=True)["status"], "in_progress")

    def test_rejects_inconsistent_sensors_and_nonfinite_values(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            with self.assertRaisesRegex(ValueError, "synchronization"):
                observation(writer, 0, camera_timestamps_ns={key: 102 for key in CAMERAS})
            with self.assertRaisesRegex(ValueError, "match camera keys"):
                observation(writer, 0, camera_timestamps_ns={})
            with self.assertRaisesRegex(ValueError, "finite"):
                observation(writer, 0, state=[float("nan")] * 14)
            with self.assertRaisesRegex(ValueError, "uint8"):
                observation(writer, 0, cameras={key: np.zeros((2, 2, 3)) for key in CAMERAS})
            observation(writer, 0)
            with self.assertRaisesRegex(ValueError, "increase"):
                observation(writer, 0)

    def test_mutated_actions_require_explicit_record(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            observation(writer, 0)
            proposal(writer)
            observation(writer, 1)
            args = dict(pre_seq=0, post_seq=1, proposed_action=np.zeros(14),
                        executed_action=np.ones(14), timestamp_ns=105, proposal_id=0, action_index=0)
            with self.assertRaisesRegex(ValueError, "action_transform"):
                writer.append_transition(**args)
            writer.append_transition(**args, metadata={"action_transform": "test offset, preserved explicitly"})
            writer.finalize(native_outcome={"success": False, "provenance": "test evaluator"})

    def test_missing_post_and_prefix_overrun_rejected(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            observation(writer, 0)
            proposal(writer, execute_prefix=1)
            observation(writer, 1)
            args = dict(pre_seq=0, proposed_action=np.zeros(14), executed_action=np.zeros(14), timestamp_ns=105)
            with self.assertRaisesRegex(ValueError, "post observation"):
                writer.append_transition(**args, post_seq=None)
            with self.assertRaisesRegex(ValueError, "prefix"):
                writer.append_transition(**args, post_seq=1, proposal_id=0, action_index=1)

    def test_checksum_detects_image_corruption(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            observation(writer, 0)
            writer.finalize(native_outcome={"success": None})
        with (self.path / "arrays/obs-0-cam_high.npy").open("ab") as stream:
            stream.write(b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_episode(self.path)

    def test_fixture_cannot_be_training_eligible_and_paths_never_overwrite(self):
        with self.assertRaisesRegex(ValueError, "training eligible"):
            EpisodeWriter(self.path, archive_metadata(training_eligible=True))
        with EpisodeWriter(self.path, archive_metadata()):
            pass
        with self.assertRaises(FileExistsError):
            EpisodeWriter(self.path, archive_metadata())

    def test_rejected_action_records_no_executed_command(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            observation(writer, 0)
            writer.append_transition(pre_seq=0, post_seq=None, proposed_action=np.zeros(14),
                                     executed_action=None, timestamp_ns=101, status="rejected",
                                     metadata={"reason": "expired"})
            summary = writer.finalize(status="aborted", native_outcome={"success": None}, reason="expired proposal")
        self.assertEqual(summary["counts"]["transitions"], 1)

    def test_malformed_reply_and_stop_ack_preserved_as_events(self):
        with EpisodeWriter(self.path, archive_metadata()) as writer:
            writer.append_event(event_type="invalid_policy_reply", timestamp_ns=100,
                                payload={"raw_text": '{"actions":[NaN]}', "reason": "nonfinite", "clock_domain": "receiver"})
            writer.append_event(event_type="stop_ack", timestamp_ns=101,
                                payload={"stopped": True, "queue_cleared": True})
            summary = writer.finalize(status="aborted", native_outcome={"success": None}, reason="invalid policy output")
        self.assertEqual(summary["counts"]["events"], 2)
        self.assertEqual(summary["counts"]["proposals"], 0)


if __name__ == "__main__":
    unittest.main()
