"""RoboTwin review: the oeh_review condition's compile, the kept seeds (L14) it carries, the adapter's checks of the
arm, and the run files (spec, panel, case lists, selection script, study cards).

The compile runs against test_matrix's fixture pod (the vendored pinned RoboTwin and OpenWAM files, a fixture
checkout, envs and checkpoint) with the real review template and teacher prompt set, on the panel cases whose tasks
the vendored checkout holds (their pinned task modules feed the workspace bounds). The selection script re-runs on
the vendored pinned step-limit files and must reproduce the committed panel and case lists byte for byte.
"""

import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oeh_eval import robotwin as robotwin_adapter
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.matrix_emit import CompileError, model_call_seconds
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.robotwin_kept_seed import SCHEMA as KEPT_SCHEMA
from oeh_eval.study import load_card, plan
from oeh_eval.tables import DETERMINISM, build_tables, render_markdown

import fixture_campaigns as fx
from fixture_campaigns import ok
from test_matrix import PINS, ROBOTWIN_FIXTURES, add_robotwin, build_pod, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/robotwin-review-panel50.yaml"
GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml"
TEMPLATE = "python/oeh-policy/examples/robotwin-review.template.json"
PANEL_NAME = "python/oeh-eval/examples/task-panel-robotwin-panel50.json"
PANEL = REPO / PANEL_NAME
FORMAL = REPO / "experiments/openwam-gpt-hybrid/robotwin/formal-cases.txt"
DEV = REPO / "experiments/openwam-gpt-hybrid/robotwin/dev-cases.txt"
SCRIPT = PACKAGE / "ops/panel/select_robotwin_panel50.py"
CARDS = {split: PACKAGE / f"examples/study/robotwin-review-{split}.yaml" for split in ("dev", "formal")}
NOTES = REPO / "python/oeh-policy/oeh_policy/teacher/robotwin/task_context.json"
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
CHECKPOINT = "OpenWAM-Alpha-Sim-RoboTwin-Full"
# Panel cases on the two tasks whose pinned modules the vendored checkout holds, both task configs and both roles.
CASES = ("stack_bowls_two__demo_clean__s2", "place_dual_shoes__demo_clean__s1", "stack_bowls_two__demo_randomized__s1")
# What a dual-arm review teacher is shown (oeh_policy.robotwin_review: the RoboDojo packet on RoboTwin's cameras).
TEACHER_INPUTS = ["cam_head", "cam_left_wrist", "cam_right_wrist", "ee_state", "gripper_command_ledger",
                  "episode_start_ee_state", "task_instruction", "task_context", "native_step", "openwam_candidate",
                  "previous_decision_record"]


def listed(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def panel_cases() -> dict[str, dict]:
    return {case["case_id"]: case for case in json.loads(PANEL.read_text(encoding="utf-8"))["benchmarks"]["robotwin"]
            ["cases"]}


def trail(start: int, kept: int) -> list[dict]:
    """The expert check's search as the pre-pass records it: each seed before `kept` rejected once, `kept` twice."""
    return ([{"seed": seed, "outcome": "failed", "error": "UnStableError"} for seed in range(start, kept)]
            + [{"seed": kept, "outcome": "completed"}, {"seed": kept, "outcome": "completed"}])


class ReviewCompileTest(unittest.TestCase):
    """The spec's review condition compiles on the fixture pod into configs the loader and its preflight accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_robotwin(self.pod)
        from oeh_policy import robotwin as policy_robotwin
        for module, name in ((robotwin_adapter, "PINNED_ROBOTWIN_COMMIT"), (policy_robotwin, "ROBOTWIN_COMMIT")):
            patcher = patch.object(module, name, self.pod["heads"]["robotwin"])  # the fixture checkout is the pin
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in (TEMPLATE, PANEL_NAME):
            shutil.copy(REPO / name, write(self.pod["oeh"] / name, ""))
        self.accounts = write(self.pod["campaign"] / "codex-accounts-astra.txt", "/fixture/codex-login\n")
        self.kept_path = self.pod["state"] / "robotwin-kept-seeds-panel50-580.126.20.json"
        # The released checkpoint's training config names the chunk: dataloader.num_frames 33 (OpenWAM fa431ec
        # configs/dataloader/robotwin.yaml), so 32 actions per generation.
        self.checkpoint_config(f"model: {CHECKPOINT}\ndataloader:\n  num_frames: 33\n")

    def checkpoint_config(self, text: str) -> None:
        """The checkpoint's config.yaml, and the observed download record (and identity) that lists it."""
        directory = self.pod["campaign"] / "checkpoints" / CHECKPOINT
        write(directory / "config.yaml", text)
        path = directory.with_name(CHECKPOINT + ".observed.json")
        observed = json.loads(path.read_text())
        observed["files_sha256"]["config.yaml"] = sha_file(directory / "config.yaml")
        write(path, json.dumps(observed, indent=2, sort_keys=True))
        self.pod["identity"]["checkpoints"][CHECKPOINT] = observed
        write(self.pod["state"] / "oeh-identity.json", json.dumps(self.pod["identity"], indent=2, sort_keys=True))

    def record(self, cases=CASES, edit=None) -> Path:
        """The kept-seed pre-pass's record for `cases`, as `find` writes it; each case keeps its start + 1."""
        panel = panel_cases()
        entries = {}
        for case_id in cases:
            case, start = panel[case_id], panel[case_id]["native_seed_start"]
            entries[case_id] = {"task_name": case["task_name"], "task_config": case["task_config"],
                                "seed": case["seed"], "native_seed_start": start, "kept_seed": start + 1,
                                "trail": trail(start, start + 1), "probed_utc": "2026-10-05T00:00:00Z"}
        record = {"schema": KEPT_SCHEMA, "source": "fixture pre-pass",
                  "panel": {"path": str(self.pod["oeh"] / PANEL_NAME), "sha256": sha_file(PANEL)},
                  "robotwin": {"root": str(self.pod["campaign"] / "RoboTwin"), "head": self.pod["heads"]["robotwin"],
                               "files_sha256": {}},
                  "openwam": {"root": "fixture", "files_sha256": {}}, "python": "fixture", "cases": entries}
        if edit is not None:
            edit(record)
        return write(self.kept_path, json.dumps(record, indent=2))

    def spec(self, name: str = "spec", edit=None) -> Path:
        """The committed spec on the fixture pod: its pins and a credential file that exists."""
        text = SPEC.read_text(encoding="utf-8")
        for key in ("robotwin", "xpolicylab"):
            text = text.replace(PINS[key], self.pod["heads"][key])
        text = text.replace("/workspace/oeh-campaign/codex-accounts-astra.txt", str(self.accounts))
        data = yaml.safe_load(text)
        if edit is not None:
            edit(data)
        return write(self.tmp / f"{name}.yaml", yaml.safe_dump(data, sort_keys=False))

    def compile(self, name: str = "out", spec: Path | None = None, cases=CASES) -> dict:
        return compile_matrix(spec or self.spec(), self.tmp / name, roots=self.pod["roots"], case_ids=list(cases))

    def preflight(self, path: Path, config=None) -> dict[str, list[str]]:
        """Every condition's preflight issues, as `matrix run` launches the case (load, freeze, preflight)."""
        with applied(launch_environment(path)):
            config = config or load_config(path)
            config.freeze_shared()
            scenario = config.make_scenario()
            issues = {}
            for condition_id, condition in config.conditions.items():
                config.freeze_condition(condition)
                attempt = AttemptPlan("preflight-only", config.split, config.scenario(config.seeds[0], condition_id),
                                      condition, self.tmp / "never-run" / condition_id)
                issues[condition_id] = scenario.preflight(attempt)
        return issues

    def test_review_configs_freeze_the_spec_teacher_the_case_task_the_chunk_and_the_kept_seed(self):
        record = self.record()
        lock = self.compile()
        spec = load_spec(self.tmp / "spec.yaml", self.pod["roots"])
        panel = panel_cases()
        self.assertEqual(sorted(case["case_id"] for case in lock["cases"]), sorted(CASES))
        self.assertEqual(lock["warnings"], [])
        self.assertEqual(lock["sources"][str(record)], sha_file(record))  # a changed record breaks the lock
        for case in lock["cases"]:
            entry = panel[case["case_id"]]
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), [DIRECT, REVIEW])
            # L14: every condition of the case starts on the seed the pre-pass kept.
            settings = data["benchmark_settings"]
            self.assertEqual(settings["kept_seed"], entry["native_seed_start"] + 1)
            self.assertIn(f"{record} (sha256 {sha_file(record)[:12]})", settings["kept_seed_source"])
            model = data["conditions"][REVIEW]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_inputs"]), ("gpt-6-astra", TEACHER_INPUTS))
            self.assertEqual(model["teacher_provider"], "Codex app-server (reasoning xhigh)")
            for key in ("gpt_model_id", "codex_weekly_quota_max_percent"):  # no slow brain, no Codex quota gate
                self.assertNotIn(key, model)
            # One native row per official call in both arms: equal budgets, so the pair can match.
            self.assertEqual(data["conditions"][REVIEW]["budgets"], data["conditions"][DIRECT]["budgets"])
            self.assertEqual(data["conditions"][REVIEW]["budgets"]["max_chunk_steps"], 1)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["max_chunk_steps"]),
                             ("review", "robotwin", 32))
            self.assertIn("checkpoint config.yaml dataloader.num_frames 33, num_frames - 1 = 32 actions per chunk",
                          frozen["max_chunk_steps_source"])
            self.assertEqual((frozen["review"]["task"], frozen["review"]["control_hz"]), (entry["task_name"], 250 / 15))
            self.assertTrue(frozen["review_control_hz_source"].startswith("oeh_policy.robotwin_hybrid.CONTROL_HZ = "
                                                                          "250/15, which the RoboTwin contract"))
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            # The first call gets the 300 s the released client gives that OpenWAM request; the Model adds 15 s.
            self.assertEqual((frozen["review"]["first_call_extra_seconds"], model_call_seconds(frozen)), (210, 315))
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            native = frozen["robotwin"]
            self.assertEqual((native["task_name"], native["task_config"], native["seed"]),
                             (entry["task_name"], entry["task_config"], entry["seed"]))
            self.assertEqual(frozen["native_step_limit"], entry["native_step_limit"])
            for side in ("left_xyz_bounds", "right_xyz_bounds"):  # derived from the pinned files at freeze
                self.assertEqual(len(frozen["review_workspace"][side]), 3)
            teacher = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                             for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(teacher, ["robotwin/SKILL.md", "robotwin/task_context.json", "robotwin/teacher_context.md",
                                       "teacher/gate_prompt.md"])
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             ":".join(str(self.pod["oeh"] / f"python/{name}") for name in ("oeh-plugins", "oeh-eval",
                                                                                          "oeh-policy", "oeh-sdk")))
            self.assertEqual(self.preflight(Path(case["config"])), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "out/matrix.lock.json")

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.robotwin (B2): the committed campaign compiles through the row (its Provider's emit,
        once per case, and no compiler-table entry), `matrix run`'s load reaches the adapter through the row's switch, and
        what the Model reads is pinned: the frozen review block, the chunk, the task, the teacher inputs, and the teacher
        files by content. Byte equality with the compiler before the move is G1-bench's (scripts/plugin-gates/g1_bench.py)."""
        from oeh_eval import plugins, robotwin_provider
        self.record()
        emitted, loaded, emit, enabled = [], [], robotwin_provider.emit, robotwin_provider.enabled

        def spy_emit(ctx, case):
            emitted.append(case["case_id"])
            return emit(ctx, case)

        def spy_enabled(cfg):
            loaded.append((cfg.get("adapter"), cfg["task_panel"]["case_id"]))
            return enabled(cfg)

        with patch.object(robotwin_provider, "emit", spy_emit):
            lock = self.compile()
        self.assertEqual(sorted(emitted), sorted(CASES))
        panel = panel_cases()
        for case in lock["cases"]:
            path = Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), robotwin_provider)
            with patch.object(robotwin_provider, "enabled", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(loaded[-1], ("robotwin", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("robotwin"))
            frozen_path = Path(case["policy_configs"]["oeh_review"]["path"])
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"], sha_file(frozen_path))
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            task = panel[case["case_id"]]["task_name"]
            self.assertEqual(frozen["review"], {
                "call_seconds": 90, "control_hz": 250 / 15, "empty_candidate_holds": 3, "first_call_extra_seconds": 210,
                "hold_reserve_s": 12, "limits": {
                    "correction_max_rotation_rad": 0.35, "correction_max_steps": 5, "correction_max_translation_m": 0.05,
                    "home_max_steps": 32, "home_open_threshold": 0.8, "row_max_rotation_rad": 0.1,
                    "row_max_translation_m": 0.02, "student_max_steps": 32},
                "max_decisions": 0, "task": task, "task_source": f"task panel case {case['case_id']}",
                "teacher": {"api": "codex_app_server", "base_url": "https://api.openai.com/v1",
                            "codex_accounts_file": str(self.accounts), "codex_program": "codex", "context_images": 6,
                            "image_max_edge": 480, "max_attempts": 4, "max_invalid": 6, "max_output_tokens": None,
                            "model": "gpt-6-astra", "prices_usd_per_million": None, "prune_above_tokens": 180000,
                            "reasoning_effort": "xhigh", "request_timeout_s": 150, "retry_delays_s": [5, 15, 30]},
                "teacher_max_wait_s": 900, "turn_seconds": 1800})
            self.assertEqual({key: frozen[key] for key in ("schema", "mode", "benchmark", "max_chunk_steps", "embodiment")},
                             {"schema": "oeh.policy.v1", "mode": "review", "benchmark": "robotwin",
                              "max_chunk_steps": 32, "embodiment": "dual_arm_ee16"})
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], TEACHER_INPUTS)
            teacher = {name: digest for name, digest in frozen["identity_files"].items() if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(REPO).as_posix() for name in teacher),
                             [f"python/oeh-policy/oeh_policy/teacher/{name}" for name in (
                                 "gate_prompt.md", "robotwin/SKILL.md", "robotwin/task_context.json",
                                 "robotwin/teacher_context.md")])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assertEqual(self.preflight(path), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "out/matrix.lock.json")

    def test_without_kept_seeds_the_compile_warns_that_conditions_search_alone(self):
        spec = self.spec("searching", lambda data: data["benchmarks"]["robotwin"].pop("kept_seeds"))
        lock = self.compile(spec=spec, cases=CASES[:1])
        data = json.loads(Path(lock["cases"][0]["config"]).read_text(encoding="utf-8"))
        self.assertNotIn("kept_seed", data["benchmark_settings"])
        [warning] = lock["warnings"]
        self.assertIn("no kept_seeds: each condition runs the official expert-check search itself", warning)

    def test_a_kept_seed_record_that_does_not_fit_the_case_is_refused(self):
        start = panel_cases()[CASES[0]]["native_seed_start"]

        def entry(**changes):
            return lambda record: record["cases"][CASES[0]].update(changes)
        for label, edit, error in (
                ("other-panel", lambda record: record["panel"].update(sha256="0" * 64), "kept seeds of another panel"),
                ("other-head", lambda record: record["robotwin"].update(head="0" * 40), "was found on RoboTwin 0{40}"),
                ("schema", lambda record: record.update(schema="x"), "is no oeh.eval.robotwin_kept_seeds.v1 record"),
                ("missing", lambda record: record["cases"].pop(CASES[0]), f"holds no kept seed for {CASES[0]}"),
                ("config", entry(task_config="demo_randomized"), "task_config 'demo_randomized' is not the panel's"),
                ("trail", entry(trail=trail(start + 1, start + 2)), "is not the expert check's search"),
                ("kept", entry(kept_seed=start + 2), f"kept_seed {start + 2} is not the seed its trail kept")):
            with self.subTest(label):
                self.record(edit=edit)
                with self.assertRaisesRegex(CompileError, error):
                    self.compile(label, cases=CASES[:1])

    def test_the_chunk_is_derived_from_the_pods_checkpoint_and_deploy_configs(self):
        self.record()
        for label, text, error in (
                ("frames-17", "dataloader:\n  num_frames: 17\n", "review: the template's max_chunk_steps 32 is not "
                                                                  "the 16 rows one OpenWAM generation gives"),
                ("no-dataloader", f"model: {CHECKPOINT}\n", "OpenWAM's chunk length is unknown")):
            with self.subTest(label):
                self.checkpoint_config(text)
                with self.assertRaisesRegex(CompileError, error):
                    self.compile(label, cases=CASES[:1])
        # A dataloader without num_frames: merge_deploy_cfg's default 33.
        self.checkpoint_config("dataloader:\n  batch_size: 8\n")
        lock = self.compile("default", cases=CASES[:1])
        frozen = json.loads(Path(lock["cases"][0]["policy_configs"]["oeh_review"]["path"]).read_text())
        self.assertIn("33, merge_deploy_cfg's default", frozen["max_chunk_steps_source"])
        # A config.yaml other than the one the observed download lists.
        config = self.pod["campaign"] / "checkpoints" / CHECKPOINT / "config.yaml"
        config.write_text("dataloader:\n  num_frames: 33\n")
        with self.assertRaisesRegex(CompileError, "is not the config.yaml the observed checkpoint download lists"):
            self.compile("edited", cases=CASES[:1])
        # deploy.yaml keeping part of each chunk (inference_horizon) shortens it: the template no longer fits.
        self.checkpoint_config("dataloader:\n  num_frames: 33\n")
        deploy = self.pod["xpl"] / "policy/OpenWAM/OpenWAM/configs/deploy.yaml"
        deploy.write_text(deploy.read_text().replace("inference_horizon: null", "inference_horizon: 8"))
        with self.assertRaisesRegex(CompileError, "max_chunk_steps 32 is not the 8 rows .* configs/deploy.yaml "
                                                  "inference_horizon 8"):
            self.compile("horizon", cases=CASES[:1])

    def test_a_first_call_beyond_the_official_request_timeout_is_refused(self):
        self.record()
        spec = self.spec("slow", lambda data: data["review"].update(first_call_extra_seconds=211))
        with self.assertRaisesRegex(CompileError, r"review: call_seconds \+ first_call_extra_seconds = 301 s exceeds "
                                                  r"the official RoboTwin client's request_timeout 300"):
            self.compile("slow", spec=spec, cases=CASES[:1])

    def test_the_spec_check_refuses_what_runs_on_robodojo_only_and_a_missing_template(self):
        on_stall = yaml.safe_load((PACKAGE / "examples/matrix/robodojo-hybrid-v4-dev.yaml").read_text())["hybrid_v4"]
        guard = yaml.safe_load(GUARD_SPEC.read_text())["review"]["guard"]

        def v4(data):
            data["conditions"][1] = {"id": "openwam_oeh_hybrid_v4", "role": "oeh_hybrid_v4", "display_name": "v4"}
            data["hybrid_v4"] = on_stall
            data["comparisons"][0]["right"] = "oeh_hybrid_v4"
        for label, edit, error in (
                ("guard", lambda data: data["review"].update(guard=guard),
                 "benchmarks.robotwin: review.guard is calibrated on RoboDojo and not ported to robotwin"),
                ("brain", lambda data: data["review"]["teacher"].update(channel="brain"),
                 "review.teacher.channel brain runs on RoboDojo only"),
                ("v4", v4, "oeh_hybrid_v4 .* runs on RoboDojo only"),
                ("template", lambda data: data["benchmarks"]["robotwin"].update(templates={}),
                 r"benchmarks.robotwin.templates names no \['review'\] template")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                load_spec(self.spec(label, edit), self.pod["roots"])

    def test_the_adapter_checks_the_review_arm_against_its_frozen_config(self):
        self.record()
        lock = self.compile(cases=CASES[:1])
        path = Path(lock["cases"][0]["config"])
        config = load_config(path)
        review = config.conditions[REVIEW]

        def issues(condition=review):
            changed = dataclasses.replace(config, conditions={**config.conditions, REVIEW: condition})
            return self.preflight(path, changed)[REVIEW]
        self.assertEqual(issues(), [])
        # The registry gates the mode: were RoboTwin's runtime without review, the frozen config is refused.
        with patch.object(robotwin_adapter, "reviewable", lambda: ("robodojo",)):
            self.assertIn("OEH policy config mode 'review'; RoboTwin runs fast or hybrid", issues())
        other = dataclasses.replace(review, model={**review.model, "teacher_model_id": "another-model"})
        self.assertTrue(any("teacher_model_id 'another-model' must name the frozen review teacher's model "
                            "'gpt-6-astra'" in item for item in issues(other)))
        bare = dataclasses.replace(review, model={k: v for k, v in review.model.items() if k != "teacher_inputs"})
        self.assertIn("model identity missing teacher_inputs", issues(bare))
        self.accounts.unlink()
        self.assertTrue(any("credential file" in item and "does not exist" in item for item in issues()))


class SpecTest(unittest.TestCase):
    def test_the_review_block_is_robodojos_formal_round_without_its_guard(self):
        spec, guard = load_spec(SPEC), load_spec(GUARD_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        robodojo = {key: value for key, value in guard["review"].items() if key != "guard"}
        self.assertEqual(spec["review"]["teacher"], robodojo["teacher"])  # api, model, effort, logins file, timings
        self.assertEqual(sorted(key for key in robodojo if spec["review"].get(key) != robodojo[key]),
                         ["first_call_extra_seconds"])  # the comment beside it says why
        self.assertEqual(set(spec["review"]), set(robodojo))
        # The first call: what the released RoboTwin client gives one OpenWAM request (the vendored pinned file).
        timeout = yaml.safe_load((ROBOTWIN_FIXTURES / "OpenWAM/benchmarks/robotwin/policy_config.yml").read_text())
        self.assertEqual(spec["review"]["call_seconds"] + spec["review"]["first_call_extra_seconds"],
                         timeout["request_timeout"])
        self.assertEqual({key: spec["defaults"][key] for key in ("wall_seconds", "decision_seconds")},
                         {key: guard["defaults"][key] for key in ("wall_seconds", "decision_seconds")})
        block = spec["benchmarks"]["robotwin"]
        self.assertEqual(list(spec["benchmarks"]), ["robotwin"])
        self.assertEqual((block["checkpoint"]["name"], block["checkpoint"]["revision"]),
                         (CHECKPOINT, "04b96af53eeeb111c64631f822efcbb82f4b186e"))
        self.assertEqual(block["pins"], {key: PINS[key] for key in ("robotwin", "xpolicylab")})
        self.assertEqual(list(block["templates"]), ["review"])
        self.assertTrue(block["kept_seeds"].endswith("/state/robotwin-kept-seeds-panel50-580.126.20.json"))
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / TEMPLATE).read_text(encoding="utf-8"))
        self.assertEqual({key: value for key, value in template["review"].items() if key not in ("task", "control_hz")},
                         spec["review"])
        self.assertEqual((template["review"]["control_hz"], template["max_chunk_steps"]), (250 / 15, 32))
        self.assertEqual(template["model_id"], spec["benchmarks"]["robotwin"]["checkpoint"]["model_id"])

    def test_both_study_cards_check_offline(self):
        for split, (count, path) in {"dev": (10, DEV), "formal": (50, FORMAL)}.items():
            planned = plan(load_card(CARDS[split]), roots={"oeh": str(REPO)})
            self.assertEqual(planned["errors"], [], split)
            self.assertEqual(planned["cases"], listed(path))
            self.assertEqual((len(planned["cases"]), len(planned["tasks"])), (count, count))
            self.assertEqual(planned["arms"], [DIRECT, REVIEW])
            self.assertEqual(planned["card"]["study"]["split"], "development" if split == "dev" else "test")
            self.assertEqual(planned["card"]["expect"]["model"]["revision"], "04b96af53eeeb111c64631f822efcbb82f4b186e")

    def test_the_determinism_note_says_what_kept_seeds_fix(self):
        note = DETERMINISM["robotwin"]
        for text in ("expert check", "kept seeds", "ends as infrastructure", "layout_mismatch"):
            self.assertIn(text, note)


class CommittedPanelTest(unittest.TestCase):
    """The committed panel and lists: 50 formal cases (every task once) and 10 development cases, disjoint."""

    def setUp(self):
        self.panel = json.loads(PANEL.read_text(encoding="utf-8"))
        self.entry = self.panel["benchmarks"]["robotwin"]
        self.formal = [case for case in self.entry["cases"] if case["role"] == "formal"]
        self.dev = [case for case in self.entry["cases"] if case["role"] == "dev"]

    def test_the_lists_are_the_panels_roles_and_name_its_hash(self):
        digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
        for path, cases in ((FORMAL, self.formal), (DEV, self.dev)):
            self.assertEqual(listed(path), [case["case_id"] for case in cases])
            self.assertIn(f"sha256 {digest}", path.read_text(encoding="utf-8"))
        self.assertEqual((list(self.panel["benchmarks"]), self.entry["status"]), (["robotwin"], "frozen"))
        self.assertEqual((len(self.formal), len(self.dev)), (50, 10))

    def test_every_task_once_stratified_and_the_development_cases_apart(self):
        limits = {task: int(value) for task, value in (
            line.split(":") for line in (ROBOTWIN_FIXTURES / "RoboTwin/task_config/_eval_step_limit.yml")
            .read_text().splitlines() if line.strip() and not line.startswith("#"))}
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        self.assertEqual(sorted(case["task_name"] for case in self.formal), sorted(limits))
        self.assertEqual(sorted(limits), sorted(notes))  # the teacher holds a note for every scored task
        for case in self.entry["cases"]:
            self.assertEqual((case["domain"], case["native_step_limit"], case["test_num"], case["instruction_type"]),
                             (case["task_name"], limits[case["task_name"]], 1, "unseen"))
            self.assertEqual(case["native_seed_start"], 100000 * (case["seed"] + 1))
        self.assertEqual({case["seed"] for case in self.formal}, {1})  # never the seed-0 block the pilots ran
        self.assertEqual({case["seed"] for case in self.dev}, {2})
        self.assertFalse({case["case_id"] for case in self.formal} & {case["case_id"] for case in self.dev})
        self.assertTrue({case["task_name"] for case in self.dev} <= {case["task_name"] for case in self.formal})

        def count(cases, *keys):
            found: dict = {}
            for case in cases:
                key = tuple(case[name] for name in keys)
                found[key] = found.get(key, 0) + 1
            return found
        self.assertEqual(count(self.formal, "horizon"), {("short",): 24, ("medium",): 18, ("long",): 8})
        self.assertEqual(count(self.formal, "horizon", "task_config"), {
            (horizon, config): size for horizon, size in (("short", 12), ("medium", 9), ("long", 4))
            for config in ("demo_clean", "demo_randomized")})
        self.assertEqual(count(self.dev, "horizon"), {("short",): 4, ("medium",): 3, ("long",): 3})
        self.assertEqual(count(self.dev, "task_config"), {("demo_clean",): 5, ("demo_randomized",): 5})
        for case in self.entry["cases"]:
            limit = case["native_step_limit"]
            self.assertEqual(case["horizon"], "short" if limit <= 400 else "medium" if limit < 900 else "long")

    def test_the_script_reproduces_the_committed_files_from_the_pinned_step_limits(self):
        def select(robotwin: Path, out: Path) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, "-B", str(SCRIPT), "--robotwin", str(robotwin), "--openwam",
                                   str(ROBOTWIN_FIXTURES / "OpenWAM"), "--out", str(out)],
                                  capture_output=True, text=True, check=False)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = select(ROBOTWIN_FIXTURES / "RoboTwin", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in (PANEL, FORMAL, DEV):
                relative = path.relative_to(REPO)
                self.assertEqual((out / relative).read_bytes(), path.read_bytes(), relative)
            # Any other step-limit file is refused: the frozen panel or nothing.
            shutil.copytree(ROBOTWIN_FIXTURES / "RoboTwin/task_config", out / "RoboTwin/task_config")
            limits = out / "RoboTwin/task_config/_eval_step_limit.yml"
            limits.write_text(limits.read_text().replace("stack_bowls_two: 900", "stack_bowls_two: 400"))
            result = select(out / "RoboTwin", out / "other")
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not the pinned file", result.stderr)
            self.assertFalse((out / "other").exists())


class ReviewTablesTest(unittest.TestCase):
    """A RoboTwin campaign with a direct and a review arm tabulates role 4 and counts the teacher's calls."""

    def test_robotwin_direct_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = fx.conditions(root)
            review = json.loads(json.dumps(raw[fx.ROLE_IDS["oeh_hybrid"]]))
            review["display_name"] = "OpenWAM reviewed by GPT-6 Astra through OEH (review mode)"
            for key in ("gpt_model_id", "gpt_provider", "gpt_inputs"):
                review["model"].pop(key, None)
            # The fixture benchmark's model_call rows name fx.GPT; the arm counts the calls of its own teacher.
            review["model"].update(teacher_model_id=fx.GPT, teacher_inputs=list(TEACHER_INPUTS))
            specs = fx.parse_conditions({fx.ROLE_IDS["direct"]: raw[fx.ROLE_IDS["direct"]], REVIEW: review})
            comparisons = fx.parse_comparisons([{"id": "direct_vs_oeh_review", "left": fx.ROLE_IDS["direct"],
                                                 "right": REVIEW, "match_on": ["seed", "initial_observation_sha256"],
                                                 "require_equal": ["budgets", "compute"]}], specs)
            source = write(root / "configs/review.json", json.dumps({"fixture": "robotwin"}))
            config = fx.FakeConfig(source, "robotwin", "stack_bowls_two", (1,), "development", specs, comparisons,
                                   {fx.ROLE_IDS["direct"]: ok(False), REVIEW: ok(True, codex_calls=3)},
                                   panel_case="stack_bowls_two__demo_randomized__s1")
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                fx.run_campaign(config, root / "runs/robotwin/case")
            tables = build_tables([root / "runs"])
        table = tables["benchmarks"]["robotwin"]
        self.assertEqual(table["roles_active"], ["direct", "oeh_review"])
        [row] = table["cases"]
        self.assertEqual((row["cells"]["oeh_review"]["codex_calls"], row["cells"]["oeh_review"]["codex_tokens"]),
                         (3, 3000))
        delta = next(d for d in table["deltas"] if d["id"] == "oeh_review-direct" and d["basis"] == "planned")
        self.assertEqual((delta["pairs"], delta["b_only"]), (1, 1))
        text = render_markdown(tables)
        self.assertIn("| 1 Direct | 4 OEH review | Δ 4−1 (p, n) |", text)
        self.assertIn(DETERMINISM["robotwin"], text)


if __name__ == "__main__":
    unittest.main()
