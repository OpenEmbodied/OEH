"""Module C3: the campaign counts the backend's serving events by role (oeh_eval.serving.EVENTS), and records exactly
what it recorded when it spelled backend.openwam's event names itself.

`trunk()` copies the sidecar loop's shared-serving lines of exp/plugin-trunk b7e94f6b1 (campaign.py:245-252, with the
literal names) as the oracle; every sequence below must give the same summary, and every row must be recorded as it came.
The names are literals here on purpose: renaming an event, an evidence key or the attachment turns this file red.
oeh-policy's tests/test_backend_events.py holds serving.EVENTS equal to the row's declaration.
"""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok, status

from oeh_eval import campaign, serving
from oeh_eval.campaign import INFRASTRUCTURE_AFFECTED_RETRIES, run_campaign
from oeh_eval.record import encoded

RETRY = {"kind": "shared_openwam_retry", "payload": {"request_id": "vla:r", "attempt": 1, "of": 3,
                                                      "error": "SharedTransportError", "delay_s": 10.0}}
FAILURE = {"kind": "shared_openwam_failure", "payload": {"request_id": "vla:f", "error": "SharedTransportError",
                                                          "timeout_s": 95.0, "replayed": False, "retries": 3}}
# Rows the campaign records and counts nothing for (the runtime's other shared kinds), and ordinary counted rows.
OTHERS = [{"kind": "shared_openwam_recovered", "payload": {"attempt": 1, "session": "s.1", "native_step": 4}},
          {"kind": "shared_openwam_recovery_failed", "payload": {"attempt": 2, "error": "OSError", "message": "x",
                                                                 "native_step": 5}},
          {"kind": "shared_openwam_abort_error", "payload": {"error": "OSError"}},
          {"kind": "cleanup_failure", "payload": {"stage": "drain_events", "error": "ConnectionError"}},
          {"kind": "teacher_summary", "payload": {"calls": 1, "retry_accounting": {"codex_damaged": False}}}]


def trunk(rows):
    """The shared-serving part of the summary as trunk b7e94f6b1 computed it."""
    summary = {"shared_openwam_retries": 0, "infrastructure_affected": False}
    for item in rows:
        kind, payload = item["kind"], item["payload"]
        if kind == "shared_openwam_failure":
            summary.setdefault("shared_openwam_failures", []).append(payload)
        if kind == "shared_openwam_retry":
            summary["shared_openwam_retries"] += 1
            summary["infrastructure_affected"] = summary["shared_openwam_retries"] >= INFRASTRUCTURE_AFFECTED_RETRIES
    return summary


class Recorder:
    """What _import_sidecar needs of an EpisodeRecorder: its manifest, and the rows and attachments it records."""

    def __init__(self, path):
        self.path = path
        self.manifest = {"scenario": {"permitted_observations": []}, "condition": {"model": "openwam"}, "frozen": {}}
        self.rows, self.attachments = [], []

    def append(self, kind, payload):
        self.rows.append({"kind": kind, "payload": payload})

    def attach(self, name, source):
        self.attachments.append(name)


def sequences():
    """Every count of retries (0-5) and failures (0-2), each placed before, among and after the other rows."""
    for retries, failures in itertools.product(range(6), range(3)):
        shared = [RETRY] * retries + [FAILURE] * failures
        yield shared + OTHERS
        yield OTHERS + shared
        yield [row for pair in itertools.zip_longest(shared, OTHERS) for row in pair if row is not None]


class SidecarImportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_every_sequence_gives_the_trunk_summary_and_records_every_row_as_it_came(self):
        cases = 0
        for rows in sequences():
            sidecar = self.root / "events.jsonl"
            sidecar.write_bytes(b"".join(encoded(row) for row in rows))
            recorder = Recorder(self.root)
            summary = campaign._import_sidecar(recorder, sidecar)
            expected = trunk(rows)
            self.assertEqual({key: summary[key] for key in expected if key in summary}, expected)
            self.assertEqual(set(expected) - set(summary), set())
            self.assertEqual("shared_openwam_failures" in summary, "shared_openwam_failures" in expected)
            self.assertEqual([encoded(row) for row in recorder.rows], [encoded(row) for row in rows])
            self.assertEqual(recorder.attachments, ["policy_events"])
            cases += 1
        self.assertEqual(cases, 54)

    def test_a_kind_the_table_does_not_name_counts_nothing(self):
        renamed = [dict(RETRY, kind="shared_openwam_retried"), dict(FAILURE, kind="shared_openwam_failed")]
        sidecar = self.root / "events.jsonl"
        sidecar.write_bytes(b"".join(encoded(row) for row in renamed))
        summary = campaign._import_sidecar(Recorder(self.root), sidecar)
        self.assertEqual((summary["shared_openwam_retries"], summary["infrastructure_affected"]), (0, False))
        self.assertNotIn("shared_openwam_failures", summary)


class SealedAttemptTest(unittest.TestCase):
    """The real campaign loop (fixture benchmark process): the evidence summary, the recorded rows and the verdict."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.count = 0

    def run_one(self, outcome, rows):
        def benchmark(command, *, cwd, env, timeout, log_path):
            result = fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            with Path(env["OEH_EVAL_EVENTS"]).open("ab") as stream:
                stream.write(b"".join(encoded(row) for row in rows))
            return result
        self.count += 1
        config = fake_config(self.root / str(self.count), "robodojo", "task", {"oeh_fast": outcome})
        output = self.root / str(self.count) / "campaign"
        with patch.object(campaign, "_run_command", side_effect=benchmark), \
                patch.object(campaign, "IO_RETRY_SECONDS", (0, 0)):
            report = run_campaign(config, output, conditions=[ROLE_IDS["oeh_fast"]])
        [row] = report["attempts"]
        attempt = output / "attempts" / row["attempt_id"]
        events = [json.loads(line) for line in (attempt / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        return row, json.loads((attempt / "seal.json").read_text(encoding="utf-8")), events

    def test_a_transport_failure_without_a_valid_result_is_infrastructure_with_the_trunk_reason(self):
        rows = [RETRY] * 3 + OTHERS[:3] + [FAILURE]
        row, seal, events = self.run_one(status("unjudged"), rows)
        self.assertEqual((row["status"], seal["failure_class"], seal["status_reason"]),
                         ("aborted", "infrastructure", "shared OpenWAM inference transport failed"))
        summary = next(e["payload"] for e in events if e["kind"] == "evidence_summary")
        self.assertEqual({key: summary[key] for key in ("shared_openwam_retries", "infrastructure_affected",
                                                        "shared_openwam_failures")},
                         {"shared_openwam_retries": 3, "infrastructure_affected": True,
                          "shared_openwam_failures": [FAILURE["payload"]]})
        recorded = [{"kind": e["kind"], "payload": e["payload"]} for e in events if e["kind"].startswith("shared_openwam_")]
        self.assertEqual([encoded(item) for item in recorded], [encoded(item) for item in rows])

    def test_with_a_valid_result_the_failure_is_recorded_and_the_attempt_stands(self):
        row, seal, events = self.run_one(ok(True), [RETRY, FAILURE])
        self.assertEqual((row["status"], seal["failure_class"]), ("completed", None))
        summary = next(e["payload"] for e in events if e["kind"] == "evidence_summary")
        self.assertEqual((summary["shared_openwam_retries"], summary["infrastructure_affected"],
                          summary["shared_openwam_failures"]), (1, False, [FAILURE["payload"]]))

    def test_an_attempt_without_serving_events_records_zero_retries_and_no_failure_key(self):
        row, seal, events = self.run_one(ok(True), [])
        summary = next(e["payload"] for e in events if e["kind"] == "evidence_summary")
        self.assertEqual((summary["shared_openwam_retries"], summary["infrastructure_affected"]), (0, False))
        self.assertNotIn("shared_openwam_failures", summary)
        self.assertEqual(serving.SESSION_ATTACHMENT, "openwam_session")
