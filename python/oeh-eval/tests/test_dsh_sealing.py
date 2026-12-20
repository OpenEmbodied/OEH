"""A DSH review episode's records pass the campaign's evidence gate and seal completed (DSH迁移线, 2026-11-19).

dsh-smoke-3's first episode sealed invalid_evidence: the DSH transport returned ``usage: None``, TeacherBrain recorded
``total_tokens: null``, and campaign._import_sidecar rejected the whole policy-event sidecar. This test plays a whole
episode through the real DshClient against the stand-in ``dsh`` (CPU only), records each call's usage exactly as
TeacherBrain does, appends those rows to an attempt's sidecar and seals it through the real campaign: any field the
gate would reject surfaces here first.
"""

import json
import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "oeh-policy" / "tests"))
import test_dsh_teacher as dsh_fixture  # noqa: E402  (the stand-in dsh, its login and packets)

from oeh_eval.record import encoded  # noqa: E402
from oeh_policy.dsh_teacher import DshClient, DshConversation  # noqa: E402
from oeh_policy.review import tool_spec  # noqa: E402
import test_outcome_recording as outcome  # noqa: E402  (module import: pytest must not collect its tests here)
from fixture_campaigns import ok  # noqa: E402


def usage_row(model: str, request_id: str, data: dict) -> dict:
    """The ``usage`` event TeacherBrain emits for one call's response (oeh_policy/teacher.py, after model_timing)."""
    usage = data.get("usage") or {}
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
    reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
    return {"kind": "usage", "payload": {
        "model_id": model, "request_id": request_id, "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"), "cached_input_tokens": cached,
        "reasoning_output_tokens": reasoning, "call_complete": True, "total_tokens": usage.get("total_tokens"),
        "cost_usd": None, "cost_source": None, "source": "provider_reported"}}


def dsh_episode_usage(root: Path) -> list[dict]:
    cfg = dsh_fixture._cfg(root)
    work = root / "teacher"
    work.mkdir()
    client = DshClient(cfg, workdir=work, prompt="P\n", tool=tool_spec())
    conversation = DshConversation(cfg, "ep", "unused", tool_spec())
    rows = []
    try:
        for n in range(len(dsh_fixture.DECISIONS)):
            conversation.add_packet(*dsh_fixture._packet(n))
            data, errors = client.create(conversation.body())
            assert errors == []
            conversation.add_output(data["output"])
            rows.append(usage_row(cfg["model"], f"teacher:ep:{n + 1}", data))
    finally:
        client.close()
    return rows


class DshSealingTest(unittest.TestCase):
    run_one = outcome.OutcomeRecordingTest.run_one  # one attempt sealed through the real campaign (fake benchmark)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.count = 0

    def tearDown(self):
        self.temp.cleanup()

    def test_a_dsh_episode_seals_completed(self):
        rows = dsh_episode_usage(self.root / "dsh")
        totals = [r["payload"]["total_tokens"] for r in rows]
        self.assertEqual(totals, [940, 3941])  # the provider's tokens of each call's own request, not 0 or None

        def append_usage(sidecar: Path) -> None:
            with sidecar.open("ab") as stream:
                for row in rows:
                    stream.write(encoded(row))

        row, seal = self.run_one("oeh_fast", ok(True), sidecar=append_usage)
        self.assertEqual((row["status"], seal["failure_class"]), ("completed", None), seal.get("evidence_issues"))
        self.assertEqual(seal.get("evidence_issues") or [], [])

    def test_a_null_usage_total_is_what_the_gate_rejects(self):
        # the dsh-smoke-3 failure, kept as the control: one call without usage voids the attempt's evidence
        def append_null(sidecar: Path) -> None:
            with sidecar.open("ab") as stream:
                stream.write(encoded(usage_row("m", "teacher:ep:1", {"usage": None})))

        row, seal = self.run_one("oeh_fast", ok(True), sidecar=append_null)
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertIn("usage requires final nonnegative total_tokens", " ".join(seal["evidence_issues"]))


if __name__ == "__main__":
    unittest.main()
