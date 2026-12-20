import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval.contracts import ActionContract, AttemptPlan, ConditionSpec, NativeOutcome, PolicyEntry, ScenarioSpec
from oeh_eval.record import EpisodeRecorder, atomic_json, validate_record


class RecordContractTest(unittest.TestCase):
    def test_seal_detects_changed_event_or_attachment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence = root / "native.json"
            evidence.write_text('{"native": true}')
            scenario = ScenarioSpec("fake", "task", 7, {"method": "reset"}, ("camera",),
                                    ActionContract("joint", ("left",), "base", "rad", {"max": 1}, 1),
                                    {"steps": 10}, ("terminal",), {"asset": "digest"})
            condition = ConditionSpec("openwam_alpha_direct", "Direct", PolicyEntry("test", root, "env", "ckpt", "eval"),
                                      {"checkpoint": "id"}, {"camera": True}, {"steps": 10}, {"gpu": 0},
                                      evidence_requirements=("native_result",))
            plan = AttemptPlan("attempt", "development", scenario, condition, root / "episode")
            recorder = EpisodeRecorder(plan, {"hash": "abc"})
            recorder.append("action_proposed", {"sha256": "a" * 64})
            recorder.attach("native_result", evidence)
            recorder.seal(NativeOutcome(True, True, False, 0.5, "layout-7", evidence), "completed")
            self.assertEqual(validate_record(plan.output)["seal"]["events"]["count"], 1)
            (plan.output / "evidence/native_result").write_text("changed")
            with self.assertRaisesRegex(ValueError, "attachment changed"):
                validate_record(plan.output)
            (plan.output / "evidence/native_result").write_text('{"native": true}')
            manifest = plan.output / "manifest.json"
            data = json.loads(manifest.read_text())
            data["frozen"]["hash"] = "changed"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "frozen manifest changed"):
                validate_record(plan.output)

    def test_interrupted_atomic_write_never_blocks_the_next_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "report.json"
            for stale in ("report.json.tmp", "report.json.tmp.tmp", ".report.json.deadbeef0000.tmp"):
                (root / stale).write_text("left by an interrupted writer")
            with patch("oeh_eval.record.os.fsync", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    atomic_json(path, {"attempt": 1})
            self.assertFalse(path.exists())
            self.assertEqual(sorted(item.name for item in root.iterdir()),
                             [".report.json.deadbeef0000.tmp", "report.json.tmp", "report.json.tmp.tmp"])
            atomic_json(path, {"attempt": 2})
            self.assertEqual(json.loads(path.read_text()), {"attempt": 2})

    def test_invalid_success_type_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scenario = ScenarioSpec("fake", "task", 0, {"method": "reset"}, ("camera",),
                                    ActionContract("joint", ("left",), "base", "rad", {"max": 1}, 1),
                                    {"steps": 10}, ("terminal",), {"asset": "digest"})
            condition = ConditionSpec("openwam_alpha_direct", "Direct", PolicyEntry("test", root, "env", "ckpt", "eval"),
                                      {"checkpoint": "id"}, {"camera": True}, {"steps": 10}, {"gpu": 0},
                                      evidence_requirements=("native_result",))
            recorder = EpisodeRecorder(AttemptPlan("a", "development", scenario, condition, root / "episode"), {})
            with self.assertRaisesRegex(ValueError, "Boolean judgment"):
                recorder.seal(NativeOutcome(True, True, 1, 1.0, "0", None), "completed")


if __name__ == "__main__":
    unittest.main()
