"""How an attempt's outcome is sealed: a valid native result stands, and every other end has a class from its cause.

Review of 2026-09-28 (eval-CLI session, reproductions in eval/cli ops/review/2026-09-28-counting): a valid native
result was sealed aborted when the runner misbehaved afterwards (e1); an evaluator I/O error lost it (e14); one
truncated sidecar line dropped every imported row (e15); a lost final drain sealed completed with missing receipts and
zero Codex calls (e4). The classes decide what the tables exclude condition-blind: infrastructure is an attempt that
never started, was killed from outside, or whose evidence the evaluator could not read; harness and cleanup_lost are the
harness's own faults (harness audit 2026-10-02); everything else is the policy's and counts against it.
"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok, status

from oeh_eval import campaign, codex_quota
from oeh_eval.campaign import run_campaign
from oeh_eval.record import encoded


def truncate_last_line(sidecar: Path) -> None:
    data = sidecar.read_bytes()
    lines = data.splitlines(keepends=True)
    sidecar.write_bytes(b"".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2])


def unacknowledged_submissions(sidecar: Path) -> None:
    with sidecar.open("ab") as stream:
        for index in range(5):  # receipts exist for t0..t2 only
            stream.write(encoded({"kind": "native_action_submitted", "payload": {"trace_id": f"t{index}"}}))


def cleanup_failure(sidecar: Path) -> None:
    with sidecar.open("ab") as stream:
        stream.write(encoded({"kind": "cleanup_failure", "payload": {"stage": "drain_events",
                                                                    "error": "ConnectionError"}}))


class OutcomeRecordingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.count = 0

    def tearDown(self):
        self.temp.cleanup()

    def run_one(self, role, outcome, *, returns=None, sidecar=None, import_sidecar=None, quota=None):
        """One attempt of ``role``; ``returns`` overrides the runner's (rc, failure), ``sidecar`` edits its events."""
        def benchmark(command, *, cwd, env, timeout, log_path):
            result = fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            if sidecar:
                sidecar(Path(env["OEH_EVAL_EVENTS"]))
            return (returns[0], returns[1], 1.0) if returns else result
        self.count += 1
        config = fake_config(self.root / str(self.count), "robodojo", "task", {role: outcome})
        output = self.root / str(self.count) / "campaign"
        with patch.object(campaign, "_run_command", side_effect=benchmark), \
                patch.object(campaign, "IO_RETRY_SECONDS", (0, 0)), \
                patch.object(campaign, "_import_sidecar", side_effect=import_sidecar or campaign._import_sidecar), \
                patch.object(codex_quota, "before_episode", side_effect=quota or codex_quota.before_episode):
            report = run_campaign(config, output, conditions=[ROLE_IDS[role]])
        [row] = report["attempts"]
        seal = json.loads((output / "attempts" / row["attempt_id"] / "seal.json").read_text(encoding="utf-8"))
        return row, seal

    def test_a_valid_native_result_stands_whatever_the_runner_did_afterwards(self):
        for label, returns in (("nonzero exit", (7, None)), ("wall clock", (-9, "wall-clock timeout"))):
            with self.subTest(label):
                row, seal = self.run_one("oeh_fast", ok(True), returns=returns)
                self.assertEqual((row["status"], seal["failure_class"]), ("completed", None))
                self.assertTrue(row["native"]["success"])
                self.assertEqual(seal["runner_issue"], returns[1] or f"runner exited {returns[0]}")

    def test_without_a_valid_result_the_cause_decides_the_class(self):
        for label, returns, expected in (
                ("host OOM kill", (-9, None), "infrastructure"),
                ("operator group kill", (-15, None), "infrastructure"),
                ("shell-reported kill", (137, None), "infrastructure"),
                ("launch failed", (None, "runner launch failed: No such file or directory"), "infrastructure"),
                ("runner error", (1, None), "policy"),
                ("wall clock", (-9, "wall-clock timeout"), "policy"),  # a hang counts: the harness may be the cause
                ("policy closed early", (-15, "the policy runtime closed the attempt (x) and the official loop was "
                                              "still running 600 s later"), "policy")):
            with self.subTest(label):
                row, seal = self.run_one("oeh_fast", status("aborted"), returns=returns)
                self.assertEqual((row["status"], seal["failure_class"], row["failure_class"]),
                                 ("aborted", expected, expected))

    def test_a_quota_refusal_never_started_and_is_infrastructure(self):
        refused = lambda condition, recorder: ["codex_weekly_quota_above_85pct (used 90%)"]
        row, seal = self.run_one("oeh_hybrid", ok(True), quota=refused)
        self.assertEqual((row["status"], seal["failure_class"]), ("preflight_failed", "infrastructure"))

    def test_evidence_reads_retry_and_a_lasting_io_failure_keeps_the_native_result(self):
        real = campaign._import_sidecar
        failures = iter([OSError(116, "Stale file handle")] * 2)

        def flaky(recorder, path):
            error = next(failures, None)
            if error:
                raise error
            return real(recorder, path)
        row, seal = self.run_one("direct", ok(True), import_sidecar=flaky)
        self.assertEqual(row["status"], "completed")  # two stale handles, then the read succeeded

        def broken(recorder, path):
            raise OSError(116, "Stale file handle")
        row, seal = self.run_one("direct", ok(True), import_sidecar=broken)
        self.assertEqual((row["status"], seal["failure_class"]), ("invalid_evidence", "infrastructure"))
        self.assertTrue(row["native"]["valid"] and row["native"]["success"])
        self.assertIn("native_result", seal["attachments"])
        self.assertIn("evaluator could not read the policy event sidecar", seal["status_reason"])

    def test_a_truncated_last_sidecar_line_keeps_every_complete_row(self):
        row, seal = self.run_one("oeh_fast", ok(True), sidecar=truncate_last_line)
        self.assertEqual((row["status"], seal["failure_class"]), ("invalid_evidence", "policy"))
        self.assertIn("ends in a truncated line", seal["status_reason"])
        events = [json.loads(line) for line in (Path(row["attempt_id"]).name and (
            self.root / str(self.count) / "campaign/attempts" / row["attempt_id"] / "events.jsonl")
            .read_text(encoding="utf-8").splitlines())]
        self.assertEqual(sum(event["kind"] == "action_proposed" for event in events), 3)  # rows before the cut

    def test_native_submissions_without_a_receipt_are_evidence_issues(self):
        row, seal = self.run_one("oeh_fast", ok(True), sidecar=unacknowledged_submissions)
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertIn("2 of 5 native submissions have no OEH receipt", seal["status_reason"])

    def test_a_lost_final_drain_keeps_a_valid_native_result_as_a_runner_issue(self):
        """Harness audit 2026-10-02 (ATTR-2): OEH's cleanup after the episode is evidence transfer direct never makes;
        its failure sealed a valid native success invalid_evidence/policy, a score of 0 in OEH arms only. The result
        stands; the gap is the runner issue, and the lost Codex usage still reads unknown, never 0 (e4)."""
        row, seal = self.run_one("oeh_hybrid", ok(True, codex_calls=2), sidecar=cleanup_failure)
        self.assertEqual((row["status"], seal["failure_class"]), ("completed", None))
        self.assertIn("OEH cleanup failure(s) (drain_events)", seal["runner_issue"])
        self.assertEqual((row["gpt_calls"], row["gpt_tokens"], row["drain_lost"]), (None, None, True))

        def tail_after_cleanup(sidecar: Path) -> None:
            unacknowledged_submissions(sidecar)  # t3 and t4, the last two, have no receipt
            cleanup_failure(sidecar)
        row, seal = self.run_one("oeh_fast", ok(True), sidecar=tail_after_cleanup)
        self.assertEqual((row["status"], seal["failure_class"]), ("completed", None))
        self.assertIn("2 of 5 native submissions have no OEH receipt (the last ones", seal["runner_issue"])

        def gap_in_the_middle(sidecar: Path) -> None:
            with sidecar.open("ab") as stream:  # t3 has no receipt, but t0 after it has one
                for trace in ("t3", "t0", "t1", "t2"):
                    stream.write(encoded({"kind": "native_action_submitted", "payload": {"trace_id": trace}}))
            cleanup_failure(sidecar)
        row, seal = self.run_one("oeh_fast", ok(True), sidecar=gap_in_the_middle)
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertIn("1 of 4 native submissions have no OEH receipt", seal["status_reason"])

    def test_an_ended_episode_whose_result_cleanup_lost_is_its_own_excluded_class(self):
        """ATTR-1: the official episode ended (the gateway's row), OEH's final cleanup recorded a failure, the runner
        exited cleanly and no native result followed. Not the arm's episode: class cleanup_lost. Any other cause is
        judged as it would be for direct, which has no such cleanup (review on PR #10)."""
        def ended(sidecar: Path, *, failure: bool = True) -> None:
            with sidecar.open("ab") as stream:
                stream.write(encoded({"kind": campaign.EPISODE_ENDED, "payload": {"native_submissions": 3}}))
                if failure:
                    stream.write(encoded({"kind": "cleanup_failure", "payload": {"stage": "final_acknowledgement",
                                                                                "error": "timeout"}}))
        row, seal = self.run_one("oeh_fast", status("aborted"), returns=(0, None), sidecar=ended)
        self.assertEqual((row["status"], seal["failure_class"]), ("aborted", "cleanup_lost"))
        self.assertIn("the official episode ended, then its native result was lost", seal["status_reason"])
        watch = (-15, "the policy runtime closed the attempt (x) and the official loop was still running 600 s later")
        for label, returns, edit in (
                ("no recorded cleanup failure", (0, None), lambda path: ended(path, failure=False)),
                ("a watch stop", watch, ended),
                ("a wall-clock kill", (-9, "wall-clock timeout"), ended),
                ("a non-zero exit", (1, None), ended)):
            with self.subTest(label):
                row, seal = self.run_one("oeh_fast", status("aborted"), returns=returns, sidecar=edit)
                self.assertEqual(seal["failure_class"], "policy")

    def test_a_policy_server_that_never_started_an_episode_is_a_harness_fault(self):
        """ATTR-3: a runtime that failed to start reports policy-fatal.json and takes no native step."""
        def fatal(sidecar: Path) -> None:
            (sidecar.parent / "policy-fatal.json").write_text(
                json.dumps({"entry": "openwam_model", "reason": "policy runtime failed to start: kernel"}))
            sidecar.write_bytes(b"")
        stopped = (-15, "the policy server can serve no further episode: policy runtime failed to start: kernel")
        row, seal = self.run_one("oeh_fast", status("aborted"), returns=stopped, sidecar=fatal)
        self.assertEqual((row["status"], seal["failure_class"]), ("aborted", "harness"))

    def test_an_evaluator_exception_before_launch_is_a_harness_fault(self):
        def broken(condition, recorder):
            raise KeyError("evaluator bug")
        row, seal = self.run_one("direct", ok(True), quota=broken)
        self.assertEqual((row["status"], seal["failure_class"]), ("aborted", "harness"))

    def test_an_exception_after_launch_stays_the_arms(self):
        """Review on PR #10: a KeyError or TypeError from the arm-written sidecar is not the harness's."""
        def malformed(recorder, path):
            raise TypeError("a sidecar row's payload is not an object")
        row, seal = self.run_one("direct", ok(True), import_sidecar=malformed)
        self.assertEqual((row["status"], seal["failure_class"]), ("aborted", "policy"))


    def test_explicit_shared_transport_failure_is_infrastructure_and_preserves_valid_scores(self):
        def failed(sidecar):
            with sidecar.open("ab") as f:
                f.write(encoded({"kind":"shared_openwam_failure", "payload":{
                    "request_id":"vla:fixture", "error":"SharedTransportError", "replayed":False}}))
        row,seal=self.run_one("oeh_fast",status("unjudged"),sidecar=failed)
        self.assertEqual((row["status"],seal["failure_class"]),("aborted","infrastructure"))
        row,seal=self.run_one("oeh_fast",ok(True),sidecar=failed)
        self.assertEqual((row["status"],seal["failure_class"]),("completed",None))

    def test_shared_transport_retries_are_counted_and_three_mark_the_attempt_affected(self):
        """Plan B (2026-11-03): a recovered session keeps the outcome; the summary carries the retry count."""
        def retried(n):
            def edit(sidecar):
                with sidecar.open("ab") as f:
                    for attempt in range(1, n + 1):
                        f.write(encoded({"kind": "shared_openwam_retry", "payload": {
                            "request_id": f"vla:{attempt}", "attempt": attempt, "of": 3,
                            "error": "SharedTransportError", "delay_s": 10}}))
            return edit
        for n, affected in ((2, False), (3, True)):
            row, seal = self.run_one("oeh_fast", ok(True), sidecar=retried(n))
            self.assertEqual((row["status"], seal["failure_class"]), ("completed", None))
            events = [json.loads(line) for line in (self.root / str(self.count) / "campaign/attempts"
                                                    / row["attempt_id"] / "events.jsonl").read_text().splitlines()]
            summary = next(e["payload"] for e in events if e["kind"] == "evidence_summary")
            self.assertEqual((summary["shared_openwam_retries"], summary["infrastructure_affected"]), (n, affected))

    def test_the_teacher_retry_accounting_reaches_the_evidence_summary(self):
        def summarized(sidecar):
            with sidecar.open("ab") as f:
                f.write(encoded({"kind": "teacher_summary", "payload": {"calls": 9, "retry_accounting": {
                    "failed_calls": 0, "holds_retry_phase": 3, "holds_first_attempt": 2, "teacher_timeouts": 1,
                    "max_attempt_seconds": 150.0, "codex_damaged": True}}}))
        row, seal = self.run_one("oeh_fast", ok(True), sidecar=summarized)
        self.assertEqual((row["status"], seal["failure_class"]), ("completed", None))
        events = [json.loads(line) for line in (self.root / str(self.count) / "campaign/attempts"
                                                / row["attempt_id"] / "events.jsonl").read_text().splitlines()]
        summary = next(e["payload"] for e in events if e["kind"] == "evidence_summary")
        self.assertTrue(summary["codex_damaged"])
        self.assertEqual(summary["teacher_retry_accounting"]["holds_retry_phase"], 3)
        row, seal = self.run_one("oeh_fast", ok(True))
        events = [json.loads(line) for line in (self.root / str(self.count) / "campaign/attempts"
                                                / row["attempt_id"] / "events.jsonl").read_text().splitlines()]
        self.assertIsNone(next(e["payload"] for e in events if e["kind"] == "evidence_summary")["codex_damaged"])

    def test_required_score_diagnostics_reach_the_attempt_report(self):
        """review-stmem v4/v5: every `matrix run` exited 1 with KeyError 'score_diagnostics' after sealing, because
        the report's evidence table lacked the requirement that config_common accepts (91805dba)."""
        import fixture_campaigns
        with patch.object(fixture_campaigns, "OEH_EVIDENCE", fixture_campaigns.OEH_EVIDENCE + ["score_diagnostics"]):
            row, seal = self.run_one("oeh_fast", ok(True))
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertIn("missing required evidence: score_diagnostics", seal["evidence_issues"])


class BenchmarkVoidTest(unittest.TestCase):
    """RoboDojo voids an episode it counts unstable (panel60: record and exclude, never rerun; review P1-B)."""

    def judge(self, log_line):
        from types import SimpleNamespace
        from oeh_eval.robodojo import RoboDojoJudge
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / "runner.log").write_text(f"...\n{log_line}\nNo more seeds to run\n", encoding="utf-8")
            result = output / "_result.json"
            result.write_text(json.dumps({"success_rate": 0.0, "eval_time": 0, "score": 0.0, "details": {}}),
                              encoding="utf-8")
            return RoboDojoJudge("3").read_native(SimpleNamespace(output=output), result)

    def test_an_unstable_episode_is_a_benchmark_void_and_an_exception_skip_is_not(self):
        from oeh_eval.contracts import NATIVE_VOID
        voided = self.judge("Success nums: 0, Fail nums: 0, Unstable nums: 1")
        self.assertFalse(voided.valid)
        self.assertTrue(voided.reason.startswith(NATIVE_VOID))
        skipped = self.judge("Success nums: 0, Fail nums: 0, Unstable nums: 0")
        self.assertFalse(skipped.reason.startswith(NATIVE_VOID))

    def test_a_voided_attempt_seals_unjudged_with_its_own_class(self):
        from fixture_campaigns import FakeJudge
        from oeh_eval.contracts import NATIVE_VOID, NativeOutcome
        void = NativeOutcome(False, False, None, None, None, None, f"{NATIVE_VOID}: Unstable nums: 1")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = fake_config(root, "robodojo", "task", {"oeh_fast": ok(True)})
            with patch.object(campaign, "_run_command", side_effect=fake_benchmark), \
                    patch.object(FakeJudge, "read_native", return_value=void):
                report = run_campaign(config, root / "campaign", conditions=[ROLE_IDS["oeh_fast"]])
            [row] = report["attempts"]
            seal = json.loads((root / "campaign/attempts" / row["attempt_id"] / "seal.json").read_text())
        self.assertEqual((row["status"], seal["failure_class"], row["failure_class"]),
                         ("unjudged", "benchmark_void", "benchmark_void"))




if __name__ == "__main__":
    unittest.main()
