"""The offline verifier must catch a missing OEH runtime as well as changed episode files."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
from verify_archive import verify  # noqa: E402

from oeh_eval.contracts import ActionContract, AttemptPlan, ConditionSpec, NativeOutcome, PolicyEntry, ScenarioSpec
from oeh_eval.record import EpisodeRecorder, encoded, sha_file


class ArchiveVerificationTest(unittest.TestCase):
    def test_missing_runtime_or_changed_episode_fails_offline_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary)
            case = archive / "campaign/lock/libero/case"
            (case / "attempts").mkdir(parents=True)
            conditions = ["openwam_direct", "openwam_oeh_fast"]
            config = case / "campaign.json"
            config.write_bytes(encoded({"conditions": conditions}))
            scenario = ScenarioSpec("libero", "case", 0, {"method": "reset"}, ("camera",),
                                    ActionContract("joint", ("action",), "base", "rad", {"max": 1}, 1),
                                    {"steps": 1}, ("terminal",), {})
            for condition_id, kind in zip(conditions, ("openwam_direct", "oeh")):
                policy = PolicyEntry(kind, archive, "env", "ckpt", "eval",
                                     endpoint="ws://127.0.0.1:1" if kind == "oeh" else None)
                condition = ConditionSpec(condition_id, condition_id, policy,
                                          {"model": "fixture"}, {"camera": True}, {"steps": 1}, {"gpu": 0},
                                          evidence_requirements=("native_result",))
                record = EpisodeRecorder(AttemptPlan(condition_id, "sealed", scenario, condition,
                                                     case / "attempts" / condition_id), {})
                record.append("observation", {"files": []})
                record.seal(NativeOutcome(True, True, False, 0.0, "0", None), "completed")
            runtime = archive / "campaign/lock/policy-runtime/libero/case/openwam_oeh_fast.r1/fast"
            runtime.mkdir(parents=True)
            (runtime / "events.jsonl").write_bytes(b"event\n")
            inventory = {"events.jsonl": sha_file(runtime / "events.jsonl")}
            (runtime / "seal.json").write_bytes(encoded({"files": inventory,
                "sha256": hashlib.sha256(encoded(inventory)).hexdigest()}))
            tables = archive / "tables.json"
            tables.write_bytes(encoded({"schema": "oeh.eval.tables.v1", "sources": {"campaigns": [{
                "path": "/workspace/oeh-campaign/campaign/lock/libero/case",
                "campaign_sha256": sha_file(config), "benchmark": "libero", "case_id": "case"}]}}))
            self.assertTrue(verify(archive, tables)["archive_complete"])
            (runtime / "seal.json").unlink()
            self.assertIn("runtime seal missing", verify(archive, tables)["errors"][0])
            (runtime / "seal.json").write_bytes(encoded({"files": inventory,
                "sha256": hashlib.sha256(encoded(inventory)).hexdigest()}))
            (case / "attempts/openwam_direct/events.jsonl").write_bytes(b"changed\n")
            self.assertIn("event file changed", verify(archive, tables)["errors"][0])


if __name__ == "__main__":
    unittest.main()
