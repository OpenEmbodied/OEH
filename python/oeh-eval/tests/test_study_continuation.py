"""A study continued by another (study.continues) on another serving layout and any driver (the formal round,
2026-10-08): the earlier study's sealed attempts all count, the continuation runs only the cases with an arm still to
seal, and the report pools both, with each replicate's parity. A continuation may itself be continued (RoboTwin ran
exclusive, then shared, then split serving): the report pools the chain, each arm counted from the first study that
sealed it. Runs on the panel60 fixture pod (test_study)."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval import compute, matrix, study
from oeh_eval.tables import continue_rows, replicate_parity

from test_default_spec import STEP_LIM, build_panel60_pod
from test_matrix import write
from test_study import DIRECT, FAST, PILOT, card_text

COMPUTE = "compute: {concurrency: 1, policy_gpu: 0, env_gpu: 0}"


class AnyDriverTest(unittest.TestCase):
    def test_a_declared_driver_of_any_takes_every_driver_of_the_gpu_model(self):
        self.assertTrue(compute.same_compute("NVIDIA L40S", "any", "NVIDIA L40S", "580.173.02"))
        self.assertTrue(compute.same_compute("NVIDIA L40S", "580.126.20", "NVIDIA L40S", "580.126.20"))
        self.assertFalse(compute.same_compute("NVIDIA L40S", "580.126.20", "NVIDIA L40S", "580.159.04"))
        self.assertFalse(compute.same_compute("NVIDIA L40S", "any", "NVIDIA A100", "580.159.04"))
        observed = {"gpu_model": "NVIDIA L40S", "driver_version": "570.133.20"}
        self.assertEqual(compute.compute_check({"policy_gpu_model": "NVIDIA L40S", "driver_version": "any"}, observed),
                         "matched")
        self.assertEqual(compute.compute_check({"policy_gpu_model": "NVIDIA L40S", "driver_version": "580.126.20"},
                                               observed), "differs")


def _cell(status, attempt, failure_class=None):
    return {"status": status, "attempt_id": attempt, "failure_class": failure_class, "condition_id": None,
            "serving": "exclusive", "compute_observed": "NVIDIA L40S / driver 580.126.20"}


def _row(campaign, cells, attempts):
    from oeh_eval.tables import NOT_PLANNED, ROLES
    full = {role: cells.get(role, {"status": NOT_PLANNED, "attempt_id": None, "condition_id": None})
            for role in ROLES}
    return {"benchmark": "robodojo", "case_id": "c1", "seed": 0, "domain": "d", "task": "t", "split": "development",
            "campaign": campaign, "campaigns": [campaign], "cells": full, "interrupted_attempts": [], "set_aside": [],
            "_attempts": attempts, "_source": {role: campaign for role in cells}}


class ContinueRowsTest(unittest.TestCase):
    def test_each_arm_counts_from_the_earlier_study_when_it_sealed_there_and_replicates_are_listed(self):
        same = {"initial_observation_sha256": "i", "action_sha256": ["a", "b"]}
        earlier = _row("/old/c1", {"direct": _cell("completed", "d"), "oeh_fast": _cell("missing", None)},
                       {"direct": same})
        later = _row("/new/c1", {"direct": _cell("completed", "d"), "oeh_fast": _cell("completed", "f")},
                     {"direct": same})  # the cross-study pair's own logic runs on real records (below)
        merged = continue_rows(earlier, later)
        self.assertEqual(merged["cells"]["direct"]["part"], "earlier")
        self.assertEqual(merged["cells"]["oeh_fast"]["part"], "continuation")
        self.assertEqual(len(merged["replicates"]), 1)
        replicate = merged["replicates"][0]
        self.assertEqual((replicate["role"], replicate["counted"]["part"], replicate["other"]["part"]),
                         ("direct", "earlier", "continuation"))
        self.assertTrue(replicate["initial_observation_identical"] and replicate["actions_identical"])
        self.assertTrue(merged["parity"]["continuation"])  # direct (earlier) vs fast (continuation): across studies

    def test_an_earlier_failure_awaiting_a_rerun_is_replaced_by_the_continuations_attempt(self):
        earlier = _row("/old/c1", {"direct": _cell("preflight_failed", "d", "infrastructure")}, {})
        later = _row("/new/c1", {"direct": _cell("completed", "d")}, {})
        merged = continue_rows(earlier, later)
        self.assertEqual(merged["cells"]["direct"]["part"], "continuation")
        self.assertEqual(merged["replicates"][0]["other"]["status"], "preflight_failed")

    def test_a_chain_folds_first_study_first_and_keeps_every_replicate(self):
        same = {"initial_observation_sha256": "i", "action_sha256": ["a", "b"]}
        first = _row("/a/c1", {"direct": _cell("completed", "d"),
                               "oeh_fast": _cell("preflight_failed", "f", "infrastructure")}, {"direct": same})
        second = _row("/b/c1", {"direct": _cell("completed", "d"), "oeh_fast": _cell("completed", "f")},
                      {"direct": same})  # the cross-study pair's own logic runs on real records (below)
        third = _row("/c/c1", {"direct": _cell("completed", "d"), "oeh_fast": _cell("completed", "f")},
                     {"direct": same})
        merged = continue_rows(continue_rows(first, second, ("A", "B")), third, ("A", "C"))
        self.assertEqual((merged["cells"]["direct"]["part"], merged["cells"]["oeh_fast"]["part"]), ("A", "B"))
        self.assertEqual(merged["_source"], {"direct": "/a/c1", "oeh_fast": "/b/c1"})
        self.assertEqual([(item["role"], item["counted"]["part"], item["other"]["part"])
                          for item in merged["replicates"]],
                         [("direct", "A", "B"), ("oeh_fast", "B", "A"), ("direct", "A", "C"), ("oeh_fast", "B", "C")])
        self.assertTrue(merged["replicates"][0]["actions_identical"] and merged["replicates"][2]["actions_identical"])
        self.assertTrue(merged["replicates"][2]["initial_observation_identical"])  # A's direct against C's
        self.assertTrue(merged["parity"]["continuation"])  # direct from A, fast from B
        self.assertEqual(merged["campaigns"], ["/a/c1", "/b/c1", "/c/c1"])

    def test_parity_names_the_first_differing_action(self):
        result = replicate_parity({"initial_observation_sha256": "i", "action_sha256": ["a", "b", "c"]},
                                  {"initial_observation_sha256": "i", "action_sha256": ["a", "x", "c"]})
        self.assertEqual((result["actions_identical"], result["first_divergence"]), (False, 1))
        result = replicate_parity({"initial_observation_sha256": "i", "action_sha256": ["a"]},
                                  {"initial_observation_sha256": "j", "action_sha256": ["a", "b"]})
        self.assertEqual((result["initial_observation_identical"], result["first_divergence"]), (False, 1))

    def test_an_attempt_that_never_ran_its_episode_is_not_compared(self):
        ran = {"initial_observation_sha256": "i", "action_sha256": ["a", "b"], "failure_class": None}
        never = {"sealed_status": "preflight_failed", "failure_class": "infrastructure", "action_sha256": []}
        result = replicate_parity(ran, never)
        self.assertFalse(result["compared"])
        self.assertIn("other attempt sealed preflight_failed (infrastructure)", result["not_compared"])
        self.assertNotIn("actions_identical", result)
        policy_failure = {**ran, "failure_class": "policy", "action_sha256": ["a", "x"]}
        self.assertTrue(replicate_parity(ran, policy_failure)["compared"])  # it ran: a real difference


class ContinuationRunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        text = self.pod["spec"].read_text(encoding="utf-8")
        self.assertIn(COMPUTE, text)
        self.any_spec = write(self.tmp / "spec-any-driver.yaml", text.replace(
            COMPUTE, "compute: {concurrency: 1, policy_gpu: 0, env_gpu: 0, driver_version: any}"))
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM), "FAKE_SUCCESS_LAYOUTS": "0,3"})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def card(self, name: str, spec: Path, output: Path, **overrides) -> dict:
        path = write(self.tmp / f"{name}.yaml", card_text(spec, output, self.pod["roots"], **overrides))
        return study.load_card(path)

    def run_study(self, loaded, **kwargs) -> int:
        return study.run(loaded, runner_id="fixture-runner", heartbeat_seconds=0.5, poll_seconds=0.2,
                         code_root=None, **kwargs)

    def test_the_continuation_runs_the_unsealed_cases_and_the_report_pools_both_studies(self):
        earlier_out, later_out = self.tmp / "earlier", self.tmp / "later"
        earlier = self.card("earlier", self.pod["spec"], earlier_out)
        self.assertEqual(self.run_study(earlier), 0)
        # One case's OEH arm is left unsealed (its pod died): the earlier study stops one attempt short.
        case = "build_tower__standard__g0__l3"
        unsealed = next((earlier_out / "lock/robodojo" / case / "attempts").glob(f"*{FAST}*"))
        (unsealed / "seal.json").unlink()
        later = self.card("later", self.any_spec, later_out,
                          **{"study.id": "fixture-continued", "study.continues": str(self.tmp / "earlier.yaml")})
        planned = study.plan(later)
        self.assertEqual(planned["errors"], [])
        self.assertEqual(planned["cases"], [case])
        self.assertEqual(planned["continues"]["earlier_id"], "fixture-study")
        self.assertEqual(planned["estimate"]["attempts"], 2)  # the case it runs, both arms
        later_out.mkdir(parents=True)
        (later_out / study.STOP_FILE).touch()
        self.assertEqual(self.run_study(later), 3)  # compiled, nothing ran
        (later_out / study.STOP_FILE).unlink()
        # A pod on another driver: the earlier lock refuses it, the continuation's (driver any) takes it.
        record = self.pod["state"] / "hosts" / "other-driver-pod" / "nvidia-smi.txt"
        write(record, "NVIDIA L40S, 570.133.20, 46068 MiB\n")
        no_live = lambda: {"error": "no nvidia-smi on the fixture host"}  # noqa: E731
        earlier_lock = json.loads((earlier_out / "lock/matrix.lock.json").read_text())
        later_lock = json.loads((later_out / "lock/matrix.lock.json").read_text())
        pending = next(item for item in earlier_lock["cases"] if item["case_id"] == case)
        self.assertIn("570.133.20", matrix.host_problem(earlier_lock, pending, hostname="other-driver-pod",
                                                        live=no_live) or "")
        self.assertIsNone(matrix.host_problem(later_lock, later_lock["cases"][0], hostname="other-driver-pod",
                                              live=no_live))
        self.assertEqual(self.run_study(later), 0)
        lock = json.loads((later_out / "lock/matrix.lock.json").read_text())
        self.assertEqual([item["case_id"] for item in lock["cases"]], [case])
        self.assertEqual(lock["cases"][0]["compute"]["driver_version"], "any")
        summary = json.loads((later_out / "results/summary.json").read_text())
        self.assertTrue(summary["final"])
        self.assertEqual(summary["cases"], 3)
        self.assertEqual(summary["arms"][DIRECT]["planned"], 3)
        self.assertEqual(summary["arms"][FAST]["planned"], 3)
        cont = summary["continuation"]
        self.assertEqual(cont["counted_by_part"], {DIRECT: {"fixture-study": 3},
                                                   FAST: {"fixture-study": 2, "fixture-continued": 1}})
        self.assertEqual(cont["pairs_across_studies"], [case])
        self.assertEqual([(item["case_id"], item["role"]) for item in cont["replicates"]], [(case, "direct")])
        self.assertTrue(cont["replicates"][0]["initial_observation_identical"])
        self.assertTrue(cont["replicates"][0]["actions_identical"])
        comparison = summary["comparisons"][0]
        self.assertEqual(comparison["pairs"], 3)
        self.assertEqual(comparison["broken_pairs"], [])
        text = (later_out / "results/summary.md").read_text()
        self.assertIn("## Continuation", text)
        self.assertIn("continues `fixture-study`", text)
        index = [json.loads(line) for line in (later_out / "trajectories/index.jsonl").read_text().splitlines()]
        self.assertEqual(len(index), 8)  # 6 earlier + 2 here
        self.assertEqual(sum(row["counted"] for row in index), 6)
        self.assertEqual({(row["study_part"], row["arm"]) for row in index if row["case_id"] == case and
                          row["counted"]}, {("fixture-study", DIRECT), ("fixture-continued", FAST)})
        found = study.parity(later)
        self.assertEqual((found["compared"], found["initial_identical"], found["actions_identical"]), (1, 1, 1))
        self.assertTrue((later_out / "results/parity.json").is_file())
        # A replicate that never ran its episode (the first shared-serving parity sealed preflight_failed) is listed
        # and left out of the counts, never reported as a difference.
        replicate = next((later_out / "lock/robodojo" / case / "attempts").glob(f"*{DIRECT}*")) / "seal.json"
        seal = json.loads(replicate.read_text())
        replicate.write_text(json.dumps({**seal, "status": "preflight_failed", "failure_class": "infrastructure"}))
        found = study.parity(later)
        self.assertEqual((found["compared"], found["not_compared"], found["actions_identical"]), (0, 1, 0))
        self.assertIn("its episode never ran", found["attempts"][0]["not_compared"])
        self.assertIn("1 not compared", study.format_parity(found))

    def test_a_continuation_of_a_continuation_pools_all_three_studies(self):
        first_out, second_out, third_out = self.tmp / "first", self.tmp / "second", self.tmp / "third"
        first = self.card("first", self.pod["spec"], first_out)
        self.assertEqual(self.run_study(first), 0)
        # Two cases' OEH arm unsealed in the first study (its pods died); the second runs both cases.
        stopped, finished = "build_tower__standard__g0__l3", "fold_clothes__random__g0__l1"
        for case in (stopped, finished):
            next((first_out / "lock/robodojo" / case / "attempts").glob(f"*{FAST}*")).joinpath("seal.json").unlink()
        second = self.card("second", self.any_spec, second_out,
                           **{"study.id": "fixture-shared", "study.continues": str(self.tmp / "first.yaml")})
        self.assertEqual(sorted(study.plan(second)["cases"]), sorted([stopped, finished]))
        self.assertEqual(self.run_study(second), 0)
        # The second study stopped before one case's OEH arm sealed (its STOP file, 2026-10-08): the third runs it.
        next((second_out / "lock/robodojo" / stopped / "attempts").glob(f"*{FAST}*")).joinpath("seal.json").unlink()
        third = self.card("third", self.any_spec, third_out,
                          **{"study.id": "fixture-split", "study.continues": str(self.tmp / "second.yaml")})
        planned = study.plan(third)
        self.assertEqual(planned["errors"], [])
        self.assertEqual([link["id"] for link in planned["continues"]["chain"]], ["fixture-study", "fixture-shared"])
        self.assertEqual(planned["continues"]["earlier_id"], "fixture-shared")
        self.assertEqual(sorted(planned["continues"]["earlier_cases"]), sorted(PILOT))
        self.assertEqual(planned["cases"], [stopped])
        self.assertTrue(any("continues fixture-shared" in note and "which continues fixture-study" in note and
                            "all 3 studies" in note for note in planned["notes"]), planned["notes"])
        self.assertEqual(self.run_study(third), 0)
        summary = json.loads((third_out / "results/summary.json").read_text())
        self.assertTrue(summary["final"])
        self.assertEqual(summary["cases"], 3)
        cont = summary["continuation"]
        self.assertEqual([link["id"] for link in cont["chain"]], ["fixture-study", "fixture-shared"])
        self.assertEqual(cont["counted_by_part"], {DIRECT: {"fixture-study": 3},
                                                   FAST: {"fixture-study": 1, "fixture-shared": 1,
                                                          "fixture-split": 1}})
        self.assertEqual(sorted(cont["pairs_across_studies"]), sorted([stopped, finished]))
        self.assertEqual(sorted((item["case_id"], item["role"], item["other"]["part"]) for item in cont["replicates"]),
                         sorted([(finished, "direct", "fixture-shared"), (stopped, "direct", "fixture-shared"),
                                 (stopped, "direct", "fixture-split")]))
        self.assertTrue(all(item["actions_identical"] for item in cont["replicates"]))
        comparison = summary["comparisons"][0]
        self.assertEqual((comparison["pairs"], comparison["broken_pairs"]), (3, []))
        text = (third_out / "results/summary.md").read_text()
        self.assertIn("continues `fixture-shared`", text)
        self.assertIn("which continues `fixture-study`", text)
        index = [json.loads(line) for line in (third_out / "trajectories/index.jsonl").read_text().splitlines()]
        self.assertEqual(len(index), 12)  # 6 + 4 + 2
        self.assertEqual(sum(row["counted"] for row in index), 6)
        self.assertEqual({(row["study_part"], row["arm"]) for row in index if row["case_id"] == stopped and
                          row["counted"]}, {("fixture-study", DIRECT), ("fixture-split", FAST)})
        found = study.parity(third)
        self.assertEqual(found["continues"], ["fixture-study", "fixture-shared"])
        self.assertEqual(sorted(row["against"] for row in found["attempts"]), ["fixture-shared", "fixture-study"])
        self.assertEqual((found["compared"], found["actions_identical"]), (2, 2))
        self.assertIn("vs fixture-study and fixture-shared", study.format_parity(found))

    def test_tries_an_earlier_study_lost_to_infrastructure_count_against_the_rerun_cap(self):
        first_out, second_out = self.tmp / "first", self.tmp / "second"
        first = self.card("first", self.pod["spec"], first_out)
        self.assertEqual(self.run_study(first), 0)
        case = "build_tower__standard__g0__l3"
        refused = next((first_out / "lock/robodojo" / case / "attempts").glob(f"*{FAST}*"))
        seal = json.loads((refused / "seal.json").read_text())
        (refused / "seal.json").write_text(json.dumps({**seal, "status": "preflight_failed",
                                                       "failure_class": "infrastructure"}))
        (refused.parent.parent / "superseded-infra" / f"{refused.name}.2026-10-08T090000Z").mkdir(parents=True)
        second = self.card("second", self.any_spec, second_out,
                           **{"study.id": "fixture-shared", "study.continues": str(self.tmp / "first.yaml")})
        self.assertEqual(study.plan(second)["cases"], [case])
        second_out.mkdir(parents=True)
        (second_out / study.STOP_FILE).touch()
        self.assertEqual(self.run_study(second), 3)  # compiled, nothing ran
        lock = json.loads((second_out / "lock/matrix.lock.json").read_text())
        prior = study.prior_infrastructure(study.plan(second)["continues"], lock)
        self.assertEqual(prior, {case: {refused.name: 2}})  # its sealed attempt and the copy set aside before it

    def test_every_study_of_a_chain_needs_its_own_id_and_the_chain_cannot_loop(self):
        self.card("first", self.pod["spec"], self.tmp / "first")
        self.card("second", self.any_spec, self.tmp / "second",
                  **{"study.id": "fixture-shared", "study.continues": str(self.tmp / "first.yaml")})
        third = self.card("third", self.any_spec, self.tmp / "third",
                          **{"study.id": "fixture-study", "study.continues": str(self.tmp / "second.yaml")})
        self.assertTrue(any("its own study.id" in error for error in study.plan(third)["errors"]))
        self.card("loop-a", self.any_spec, self.tmp / "loop-a",
                  **{"study.id": "loop-a", "study.continues": str(self.tmp / "loop-b.yaml")})
        self.card("loop-b", self.any_spec, self.tmp / "loop-b",
                  **{"study.id": "loop-b", "study.continues": str(self.tmp / "loop-a.yaml")})
        looped = self.card("loop-c", self.any_spec, self.tmp / "loop-c",
                           **{"study.id": "loop-c", "study.continues": str(self.tmp / "loop-a.yaml")})
        self.assertTrue(any("loops back" in error for error in study.plan(looped)["errors"]))

    def test_a_continuation_must_keep_the_design_and_arms(self):
        earlier = self.card("earlier", self.pod["spec"], self.tmp / "earlier")
        self.assertEqual(self.run_study(earlier, only_arms=[DIRECT]), 0)  # direct only: the study stays incomplete
        self.assertFalse((self.tmp / "earlier/results/summary.json").exists())
        later = self.card("later", self.any_spec, self.tmp / "later",
                          **{"study.id": "fixture-continued", "study.continues": str(self.tmp / "earlier.yaml"),
                             "design.alpha": 0.01})
        planned = study.plan(later)
        self.assertTrue(any("the design differs" in error and "alpha" in error for error in planned["errors"]),
                        planned["errors"])
        same = self.card("same", self.any_spec, self.tmp / "same",
                         **{"study.id": "fixture-continued", "study.continues": str(self.tmp / "earlier.yaml")})
        self.assertEqual(sorted(study.plan(same)["cases"]), sorted(PILOT))  # every case has its OEH arm to seal

    def test_study_serve_needs_a_spec_with_shared_serving(self):
        import io
        from oeh_eval.console import Console
        stream = io.StringIO()
        loaded = self.card("exclusive", self.pod["spec"], self.tmp / "exclusive")
        self.assertEqual(study.serve(loaded, print_only=True, console=Console(stream=stream, color=False)), 1)
        self.assertIn("does not declare shared serving", stream.getvalue())

    def test_an_unresolved_continuation_is_valid_offline_and_refused_on_the_pod(self):
        later = self.card("later", self.any_spec, self.tmp / "later",
                          **{"study.id": "fixture-continued", "study.continues": str(self.tmp / "earlier.yaml")})
        self.card("earlier", self.pod["spec"], self.tmp / "earlier")  # never run: no study.json, no lock
        planned = study.plan(later)
        self.assertEqual(planned["errors"], [])
        self.assertTrue(any("no study.json and lock" in warning for warning in planned["warnings"]))
        errors, _ = study.environment(planned, code_root=None)
        self.assertTrue(any("a continuation runs where the study it continues ran" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
