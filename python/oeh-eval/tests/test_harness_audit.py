"""The harness audit of 2026-10-02, P0 items 1 to 4: observed compute, exclusions and harness actions per arm, and
several models in one arm role on one harness (the main fixes' own tests sit beside the code they change:
test_outcome_recording, test_matrix, oeh-policy's test_deploy)."""

import dataclasses
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fixture_campaigns as fx
from fixture_campaigns import ok, status

from oeh_eval import compute
from oeh_eval.campaign import run_campaign
from oeh_eval.models import MODEL_ROLES, _strip_policy, harness_differences, variant_arguments
from oeh_eval.record import encoded
from oeh_eval import tables as tables_module
from oeh_eval.tables import build_tables, render_markdown

HYBRID = fx.ROLE_IDS["oeh_hybrid"]


class LiveComputeTest(unittest.TestCase):
    def test_nvidia_smi_rows_parse_and_compare_with_the_declared_compute(self):
        live = compute.parse_live("NVIDIA L40S, 580.159.04, 46068 MiB, GPU-a\nNVIDIA L40S, 580.159.04, 46068 MiB, GPU-b\n")
        self.assertEqual((live["gpu_model"], live["driver_version"], len(live["gpus"])),
                         ("NVIDIA L40S", "580.159.04", 2))
        declared = {"policy_gpu_model": "NVIDIA L40S", "driver_version": "580.159.04"}
        self.assertEqual(compute.compute_check(declared, live), "matched")
        self.assertEqual(compute.compute_check({**declared, "driver_version": "570.133.20"}, live), "differs")
        self.assertEqual(compute.compute_check(declared, {"error": "nvidia-smi not found on this host"}), "not_observed")
        self.assertEqual(compute.compute_check({}, live), "not_observed")
        mixed = compute.parse_live("NVIDIA L40S, 580.159.04, 1 MiB\nNVIDIA L40S, 570.133.20, 1 MiB\n")
        self.assertIsNone(mixed["driver_version"])  # a host whose GPUs disagree never matches
        self.assertEqual(compute.compute_check(declared, mixed), "not_observed")
        self.assertIn("error", compute.parse_live(""))

    def test_a_host_without_nvidia_smi_reports_why(self):
        with patch("shutil.which", return_value=None):
            self.assertEqual(compute.live_gpu(), {"error": "nvidia-smi not found on this host"})


def harness_rows(sidecar: Path) -> None:
    with sidecar.open("ab") as stream:
        for kind, payload in (("review_harness_action", {"kind": "hold", "native_step": 3}),
                              ("review_harness_action", {"kind": "hold", "native_step": 9}),
                              ("review_harness_action", {"kind": "fallback", "native_step": 12}),
                              ("teacher_failed", {"request_id": "r1", "error": "TimeoutError"}),
                              ("model_failure", {"request_id": "r2", "error": "TimeoutError"})):
            stream.write(encoded({"kind": kind, "payload": payload}))


class PerArmColumnsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_harness_actions_exclusions_and_compute_are_counted_per_arm(self):
        runs = self.root / "runs"

        def benchmark(command, *, cwd, env, timeout, log_path):
            result = fx.fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            if env["OEH_EVAL_CONDITION"] == HYBRID:
                harness_rows(Path(env["OEH_EVAL_EVENTS"]))
            return result

        live = compute.parse_live("NVIDIA L40S, 580.159.04, 46068 MiB, GPU-a\n")
        with patch("oeh_eval.compute.live_gpu", return_value=live):
            config = fx.fake_config(runs, "libero", "a", {"direct": ok(True), "oeh_fast": ok(True),
                                                          "oeh_hybrid": ok(False, codex_calls=1)})
            with patch("oeh_eval.campaign._run_command", side_effect=benchmark):
                run_campaign(config, runs / "libero" / "a")
        # A second case whose OEH fast attempt the harness lost after the episode ended: excluded for every arm.

        def lost(command, *, cwd, env, timeout, log_path):
            result = fx.fake_benchmark(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            if env["OEH_EVAL_CONDITION"] == fx.ROLE_IDS["oeh_fast"]:
                with Path(env["OEH_EVAL_EVENTS"]).open("ab") as stream:
                    stream.write(encoded({"kind": "official_episode_ended", "payload": {"native_submissions": 3}}))
                    stream.write(encoded({"kind": "cleanup_failure", "payload": {"stage": "close_episode",
                                                                                "error": "timeout"}}))
                return 0, None, 1.0
            return result
        config = fx.fake_config(runs, "libero", "b", {"direct": ok(True), "oeh_fast": status("aborted"),
                                                      "oeh_hybrid": ok(True, codex_calls=1)})
        with patch("oeh_eval.campaign._run_command", side_effect=lost):
            run_campaign(config, runs / "libero" / "b")
        tables = build_tables([runs])
        table = tables["benchmarks"]["libero"]
        hybrid = table["aggregates"]["oeh_hybrid"]
        self.assertEqual(hybrid["harness_actions"], {"holds": 2, "fallbacks": 1, "teacher_failures": 1,
                                                     "model_failures": 1, "cleanup_failures": 0})
        self.assertEqual(table["aggregates"]["oeh_fast"]["harness_actions"]["cleanup_failures"], 1)
        self.assertEqual(hybrid["harness_action_episodes"], 1)
        # Case a ran with a live reading; the fixture declares no GPU, so it is not comparable; b had no reading.
        self.assertEqual(table["aggregates"]["direct"]["compute_checks"],
                         {"matched": 0, "differs": 0, "not_observed": 2})
        fast = table["aggregates"]["oeh_fast"]
        self.assertEqual(fast["failure_classes"]["cleanup_lost"], 1)
        self.assertEqual([(item["case_id"], item["failure_class"]) for item in table["arm_exclusions"]["oeh_fast"]],
                         [("b", "cleanup_lost")])
        delta = next(d for d in table["deltas"] if (d["b"], d["a"], d["basis"]) == ("oeh_fast", "direct", "planned"))
        self.assertEqual(delta["pairs"], 1)  # case b left out for both arms, not scored 0 for OEH fast
        self.assertIn("OEH cleanup lost the native result", delta["excluded"][0]["reason"])
        self.assertTrue(tables["interim"])
        markdown = render_markdown(tables)
        self.assertIn("### Harness actions, exclusions and compute per arm", markdown)
        self.assertIn("| 3 OEH hybrid | 2 | 1 | 1 | 1 | 0 | 1 | none | 0 / 0 / 2 |", markdown)
        self.assertIn("| 2 OEH fast | b | 0 | cleanup_lost |", markdown)


class ModelComparisonTest(unittest.TestCase):
    """CFG-4 / TIME-8: a second model in one arm role is tabulated beside the first, only on the same harness."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.main = self.root / "main"
        for task, outcomes in (("a", {"direct": ok(False), "oeh_fast": ok(False), "oeh_hybrid": ok(True, codex_calls=1)}),
                               ("b", {"direct": ok(False), "oeh_fast": ok(True), "oeh_hybrid": ok(False, codex_calls=1)})):
            fx.build_case(self.main, "libero", task, outcomes)

    def tearDown(self):
        self.temp.cleanup()

    def variant(self, name: str, outcomes, *, model="gpt-7-other", edit=None) -> Path:
        root = self.root / name
        for task, outcome in outcomes.items():
            # The same checkout as the main arms (the policy directories under self.main), its own config file.
            with patch.object(fx, "GPT", model):
                config = fx.fake_config(self.root / "configs-for" / name, "libero", task, {"oeh_hybrid": outcome})
                config = dataclasses.replace(config, conditions=fx.parse_conditions(
                    {HYBRID: fx.conditions(self.main)[HYBRID]}))
            spec = config.conditions[HYBRID]
            if edit:
                spec = edit(spec)
            config = dataclasses.replace(config, conditions={HYBRID: spec}, comparisons=())
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                run_campaign(config, root / "libero" / task)
        return root

    def test_a_second_model_on_the_same_harness_is_compared_beside_the_first(self):
        other = self.variant("other", {"a": ok(True, codex_calls=1), "b": ok(True, codex_calls=1)})
        tables = build_tables([self.main], variants={"GPT-7": [other]})
        entry = tables["models"]["libero"]
        self.assertEqual((entry["role"], entry["variants"][0]["label"], entry["variants"][0]["model"]),
                         ("oeh_hybrid", "GPT-7", "gpt-7-other"))
        self.assertIn("2 case(s) checked", entry["harness_check"])
        deltas = {(d["id"], d["basis"]): d for d in entry["variants"][0]["deltas"]}
        versus_main = deltas[("GPT-7 − 3 OEH hybrid (main tables)", "planned")]
        self.assertEqual((versus_main["pairs"], versus_main["b_only"], versus_main["a_only"]), (2, 1, 0))
        versus_direct = deltas[("GPT-7 − 1 Direct", "planned")]
        self.assertEqual((versus_direct["b_only"], versus_direct["a_only"]), (2, 0))
        # The main tables are unchanged by the variant.
        self.assertEqual(tables["benchmarks"]["libero"]["aggregates"]["oeh_hybrid"]["successes"], 1)
        self.assertIn("## Models compared on one harness", render_markdown(tables))

    def test_variant_pairs_are_checked_on_the_variants_own_attempts(self):
        """Review on PR #10: the variant's deltas reused the main arms' pair records, so a variant attempt that saw
        another initial observation than the arm it is compared with still counted as a pair."""
        other = self.variant("moved", {"a": ok(True, codex_calls=1, frame="elsewhere"), "b": ok(True, codex_calls=1)})
        # A different camera frame is a different outcome on these simulators, not a different setup; counted as one
        # here so the test sees which attempts the pair was computed from (the main arms' pairs all match).
        with patch.object(tables_module, "NON_COMPARABLE",
                          tables_module.NON_COMPARABLE | {"initial_observation_mismatch"}):
            entry = build_tables([self.main], variants={"GPT-7": [other]})["models"]["libero"]
        deltas = {(d["id"], d["basis"]): d for d in entry["variants"][0]["deltas"]}
        # The lock declares OEH fast vs OEH hybrid: checked on the variant's attempt, case a leaves.
        for compared in ("2 OEH fast", "3 OEH hybrid (main tables)"):
            delta = deltas[(f"GPT-7 − {compared}", "planned")]
            self.assertEqual((delta["pairs"], delta["unchecked_pairs"]), (1, 0), compared)
            self.assertEqual([item["case_id"] for item in delta["excluded"]], ["a"])
            self.assertIn("initial_observation_mismatch", delta["excluded"][0]["reason"])
        # No declared comparison with direct: paired by case only and counted as such, as in the main tables.
        versus_direct = deltas[("GPT-7 − 1 Direct", "planned")]
        self.assertEqual((versus_direct["pairs"], versus_direct["unchecked_pairs"]), (2, 2))

    def test_a_model_run_on_other_settings_is_refused(self):
        def longer_wall(spec):
            return dataclasses.replace(spec, budgets={**spec.budgets, "wall_seconds": 120})
        other = self.variant("slow", {"a": ok(True, codex_calls=1)}, edit=longer_wall)
        with self.assertRaisesRegex(ValueError, r"model comparison refused: .*budgets\.wall_seconds differs \(60 vs 120\)"):
            build_tables([self.main], variants={"GPT-7": [other]})

    def test_a_variant_needs_a_main_arm_of_its_role(self):
        main = self.root / "direct-only"
        config = fx.fake_config(main, "libero", "a", {"direct": ok(True)})
        config = dataclasses.replace(config, conditions={fx.ROLE_IDS["direct"]: config.conditions[fx.ROLE_IDS["direct"]]},
                                     comparisons=())
        with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
            run_campaign(config, main / "libero" / "a")
        other = self.variant("other", {"a": ok(True, codex_calls=1)})
        with self.assertRaisesRegex(ValueError, "no 3 OEH hybrid arm in the main tables"):
            build_tables([main], variants={"GPT-7": [other]})

    def test_model_fields_are_the_only_ones_set_aside(self):
        spec = {"id": "x", "display_name": "x", "policy": {"kind": "oeh"}, "budgets": {"wall_seconds": 60},
                "model": {"model_id": "OpenWAM with A", "gpt_model_id": "a", "checkpoint_sha256": "c"}}
        manifest = {"benchmark": "libero", "task": "t", "seeds": [0], "split": "development",
                    "benchmark_settings": {}, "condition_specs": {"x": spec}, "frozen": {}}
        other = json.loads(json.dumps(manifest))
        other["condition_specs"]["x"]["model"].update(model_id="OpenWAM with B", gpt_model_id="b")
        self.assertEqual(harness_differences(manifest, "x", other, "x"), [])
        other["condition_specs"]["x"]["model"]["checkpoint_sha256"] = "d"
        self.assertEqual(harness_differences(manifest, "x", other, "x"),
                         ['condition: model.checkpoint_sha256 differs ("c" vs "d")'])

    def test_how_the_teacher_is_reached_is_set_aside_but_its_limits_are_not(self):
        gpt = {"review": {"teacher": {"api": "codex_app_server", "model": "gpt-5", "reasoning_effort": "high",
                                      "codex_accounts_file": "/a", "codex_program": "codex",
                                      "prices_usd_per_million": {"input": 1}, "timeout_seconds": 30}}}
        claude = {"review": {"teacher": {"api": "anthropic_messages", "model": "claude", "reasoning_effort": "xhigh",
                                         "api_key_file": "/k", "base_url": "https://x", "claude_accounts_file": "/c",
                                         "claude_program": "claude", "timeout_seconds": 30}}}
        self.assertEqual(_strip_policy(gpt), _strip_policy(claude))
        claude["review"]["teacher"]["timeout_seconds"] = 60
        self.assertNotEqual(_strip_policy(gpt), _strip_policy(claude))
        # Outside the teacher and brain blocks the same keys are harness settings and stay compared.
        self.assertEqual(_strip_policy({"api": "a"}), {"api": "a"})

    def test_every_role_with_a_second_model_can_take_a_variant(self):
        """The Claude-vs-GPT teacher comparison pairs v4 arms (oeh_hybrid_v4): a role the tables know is comparable,
        with a label and a pair view against direct for its deltas."""
        from oeh_eval.tables import DELTA_PAIR_KEYS, ROLE_LABELS
        self.assertEqual(MODEL_ROLES, ("oeh_hybrid", "oeh_review", "oeh_hybrid_v4"))
        for role in MODEL_ROLES:
            self.assertIn(role, ROLE_LABELS)
            self.assertIn((role, "direct"), DELTA_PAIR_KEYS)

    def test_variant_arguments(self):
        self.assertEqual(variant_arguments(["A=/x", "A=/y", "B=/z"]),
                         {"A": [Path("/x"), Path("/y")], "B": [Path("/z")]})
        with self.assertRaisesRegex(ValueError, "LABEL=DIR"):
            variant_arguments(["/x"])


if __name__ == "__main__":
    unittest.main()
