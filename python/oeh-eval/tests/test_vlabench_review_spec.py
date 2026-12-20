"""VLABench review: the oeh_review condition's compile, the adapter's checks of the arm, and the run files (spec,
review template, panel, case lists, selection script, study cards).

The compile runs against test_matrix's fixture pod with a VLABench checkout of the vendored pinned files
(fixtures/vlabench/VLABench), the vendored pinned OpenWAM benchmarks/vlabench client in the pod's XPolicyLab, envs and
the checkpoint, and the real review template and teacher prompt set. The pinned track files (about 3 MB each) are not
vendored, so the pod's track files are synthetic and so is the panel the compile reads: three cases drawn from those
files with the committed panel's fields. The selection script re-runs on the index of the pinned track files
(fixtures/vlabench/index.json) and must reproduce the committed panel and case lists byte for byte; with
OEH_TEST_VLABENCH_ROOT it first rebuilds that index from the pinned checkout.
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oeh_eval import vlabench as vlabench_adapter
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.matrix_emit import CompileError, model_call_seconds
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.study import load_card, plan
from oeh_eval.tables import DETERMINISM, build_tables, render_markdown
from oeh_eval.vlabench_client import episode_sha256
from oeh_eval.vlabench_emit import TEACHER_INPUTS as VLABENCH_TEACHER_INPUTS

import fixture_campaigns as fx
from fixture_campaigns import ok
from test_matrix import build_pod, checkpoint, fingerprint, git_commit, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
FIXTURES = PACKAGE / "tests/fixtures/vlabench"
SPEC = PACKAGE / "examples/matrix/vlabench-review-panel50.yaml"
GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml"
ROBOTWIN_SPEC = PACKAGE / "examples/matrix/robotwin-review-panel50.yaml"
TEMPLATE = "python/oeh-policy/examples/vlabench-review.template.json"
PANEL_NAME = "python/oeh-eval/examples/task-panel-vlabench-panel50.json"
PANEL = REPO / PANEL_NAME
FORMAL = REPO / "experiments/openwam-gpt-hybrid/vlabench/formal-cases.txt"
DEV = REPO / "experiments/openwam-gpt-hybrid/vlabench/dev-cases.txt"
SCRIPT = PACKAGE / "ops/panel/select_vlabench_panel50.py"
INDEX = FIXTURES / "index.json"
CARDS = {split: PACKAGE / f"examples/study/vlabench-review-{split}.yaml" for split in ("dev", "formal")}
NOTES = REPO / "python/oeh-policy/oeh_policy/teacher/vlabench/task_context.json"
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
CHECKPOINT = "OpenWAM-Alpha-Sim-VLABench"
WEIGHTS = "checkpoint_step_40000.safetensors"  # a fixture name: the released file's is read from the pod's record
PINS = {"vlabench": "cf588fe60c0c7282174fe979f5913170cfe69017",
        "xpolicylab": "fa431ecd893ee706883e64fe5fe1464ec8cd928d"}
TRACKS = ("track_1_in_distribution", "track_2_cross_category", "track_3_common_sense", "track_4_semantic_instruction",
          "track_6_unseen_texture")
# The pod panel's cases: (track, task, episode, role) on synthetic track files; one task on the Evaluator's default
# step limit and two whose series set their own, longer and shorter (the pinned configs/task_config.json).
POD_CASES = {"t1__select_toy__e1": ("track_1_in_distribution", "select_toy", 1, "formal"),
             "t2__add_condiment__e0": ("track_2_cross_category", "add_condiment", 0, "formal"),
             "t6__select_painting__e2": ("track_6_unseen_texture", "select_painting", 2, "dev")}
LIMIT_SOURCES = {"select_toy": "evaluation/evaluator/base.py:72 default 200 (configs/task_config.json "
                               "select_toy_series sets no evaluation.max_episode_length)",
                 "add_condiment": "configs/task_config.json add_condiment_series evaluation.max_episode_length: 300",
                 "select_painting": "configs/task_config.json select_painting_series evaluation.max_episode_length: "
                                    "100"}
EPISODES = 3  # synthetic episodes per task on the pod
# The logins file the spec's teacher names (a path, never a credential); the fixture pod gets one of the same name.
ACCOUNTS = yaml.safe_load(SPEC.read_text(encoding="utf-8"))["review"]["teacher"]["codex_accounts_file"]


def listed(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def committed_cases() -> list[dict]:
    return json.loads(PANEL.read_text(encoding="utf-8"))["benchmarks"]["vlabench"]["cases"]


def synthetic_track(track: str, tasks) -> dict:
    """A track file's shape: task -> episode configs; texture randomness on track 6, as the pinned one asks."""
    randomness = {"texture": True} if track == "track_6_unseen_texture" else {}
    return {task: [{"fixture_episode": f"{track}/{task}/{index}",
                    "task": {"components": [{"name": f"{task}_target", "randomness": randomness}]}}
                   for index in range(EPISODES)] for task in tasks}


def add_vlabench(pod: dict) -> None:
    """A VLABench checkout of the vendored pinned files with synthetic track files, its asset-tree fingerprint, env,
    pip freeze and checkpoint; the vendored pinned OpenWAM benchmarks/vlabench client in the pod's XPolicyLab (a new
    fixture commit); a panel of POD_CASES on those track files. The checkout is not the upstream commit, so tests patch
    the pinned VLABench commit to its head."""
    campaign, state, oeh = pod["campaign"], pod["state"], pod["oeh"]
    root = campaign / "VLABench"
    shutil.copytree(FIXTURES / "VLABench", root)
    tasks = {}
    for track, task, _, _ in POD_CASES.values():
        tasks.setdefault(track, []).append(task)
    for track in TRACKS:
        write(root / "VLABench/configs/evaluation/tracks" / f"{track}.json",
              json.dumps(synthetic_track(track, tasks.get(track, ["select_fruit"])), indent=1))
    pod["heads"]["vlabench"] = git_commit(root)
    pod["identity"]["vlabench"] = {"root": str(root), "head": pod["heads"]["vlabench"]}
    fingerprint(state / "vlabench-asset-fingerprint.json", root / "VLABench/assets")
    write(campaign / "envs/vlabench/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n').chmod(0o755)
    write(state / "pip-freeze-vlabench.txt", "dm-control==1.0.22\nmujoco==3.2.2\nnumpy==1.25.0\n")
    # XPolicyLab with the pinned OpenWAM VLABench client and the real server module (the pod's has placeholders).
    openwam = pod["xpl"] / "policy/OpenWAM/OpenWAM"
    shutil.copytree(FIXTURES / "OpenWAM", openwam, dirs_exist_ok=True)
    pod["heads"]["xpolicylab"] = git_commit(pod["xpl"])
    pod["identity"]["xpolicylab"]["head"] = pod["heads"]["xpolicylab"]
    pod["identity"]["checkpoints"][CHECKPOINT] = checkpoint(campaign / "checkpoints", CHECKPOINT, "f" * 40, WEIGHTS)
    write(state / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    write(oeh / PANEL_NAME, json.dumps(pod_panel(root), indent=2))
    shutil.copy(REPO / TEMPLATE, write(oeh / TEMPLATE, ""))


def pod_panel(root: Path, edit=None) -> dict:
    """The committed panel's frame with POD_CASES on the pod's track files, as the selection script writes cases."""
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    panel = json.loads(PANEL.read_text(encoding="utf-8"))
    cases = []
    for case_id, (track, task, episode, role) in POD_CASES.items():
        path = root / "VLABench/configs/evaluation/tracks" / f"{track}.json"
        episodes = json.loads(path.read_text(encoding="utf-8"))[task]
        cases.append({"case_id": case_id, "role": role, "domain": track, "track": track, "task_name": task,
                      "primitive": task, "episode": episode, "n_episodes": 1,
                      "native_step_limit": index["step_limits"][task], "track_episodes": len(episodes),
                      "track_sha256": sha_file(path), "episode_config_sha256": episode_sha256(episodes[episode])})
    if edit is not None:
        edit(cases)
    panel["benchmarks"]["vlabench"]["cases"] = cases
    return panel


class ReviewCompileTest(unittest.TestCase):
    """The spec's review condition compiles on the fixture pod into configs the loader and its preflight accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_vlabench(self.pod)
        from oeh_policy import vlabench as policy_vlabench
        for module, name in ((vlabench_adapter, "PINNED_VLABENCH_COMMIT"), (policy_vlabench, "VLABENCH_COMMIT")):
            patcher = patch.object(module, name, self.pod["heads"]["vlabench"])  # the fixture checkout is the pin
            patcher.start()
            self.addCleanup(patcher.stop)
        self.accounts = write(self.pod["campaign"] / Path(ACCOUNTS).name, "/fixture/codex-login\n")
        # The released checkpoint's training config names the chunk: dataloader.num_frames 33 (OpenWAM fa431ec
        # configs/dataloader/vlabench.yaml), so 32 actions per generation.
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

    def spec(self, name: str = "spec", edit=None) -> Path:
        """The committed spec on the fixture pod: its pins and a credential file that exists."""
        text = SPEC.read_text(encoding="utf-8")
        for key in ("vlabench", "xpolicylab"):
            text = text.replace(PINS[key], self.pod["heads"][key])
        text = text.replace(ACCOUNTS, str(self.accounts))
        data = yaml.safe_load(text)
        if edit is not None:
            edit(data)
        return write(self.tmp / f"{name}.yaml", yaml.safe_dump(data, sort_keys=False))

    def compile(self, name: str = "out", spec: Path | None = None, cases=tuple(POD_CASES)) -> dict:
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

    def test_review_configs_freeze_the_spec_teacher_the_case_task_and_the_chunk(self):
        lock = self.compile()
        spec = load_spec(self.tmp / "spec.yaml", self.pod["roots"])
        panel = {case["case_id"]: case for case in pod_panel(self.pod["campaign"] / "VLABench")["benchmarks"]
                 ["vlabench"]["cases"]}
        self.assertEqual(sorted(case["case_id"] for case in lock["cases"]), sorted(POD_CASES))
        self.assertEqual(lock["warnings"], [])
        teacher = spec["review"]["teacher"]
        for case in lock["cases"]:
            entry = panel[case["case_id"]]
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), [DIRECT, REVIEW])
            settings = data["benchmark_settings"]
            self.assertEqual({key: settings[key] for key in ("track", "task_name", "episode", "native_step_limit",
                                                             "track_episodes", "track_sha256",
                                                             "episode_config_sha256", "n_episodes")},
                             {key: entry[key] for key in ("track", "task_name", "episode", "native_step_limit",
                                                          "track_episodes", "track_sha256", "episode_config_sha256",
                                                          "n_episodes")})
            self.assertEqual((settings["source_commit"], data["seeds"]), (self.pod["heads"]["vlabench"],
                                                                          [entry["episode"]]))
            self.assertIn(LIMIT_SOURCES[entry["task_name"]], settings["native_step_limit_source"])
            model = data["conditions"][REVIEW]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_inputs"]),
                             (teacher["model"], VLABENCH_TEACHER_INPUTS))
            self.assertEqual(model["teacher_provider"], f"Codex app-server (reasoning {teacher['reasoning_effort']})")
            for key in ("gpt_model_id", "codex_weekly_quota_max_percent"):  # no slow brain, no Codex quota gate
                self.assertNotIn(key, model)
            self.assertNotIn("teacher_model_id", data["conditions"][DIRECT]["model"])
            # One native row per predict in both arms: equal budgets, so the pair can match.
            self.assertEqual(data["conditions"][REVIEW]["budgets"], data["conditions"][DIRECT]["budgets"])
            self.assertEqual(data["conditions"][REVIEW]["budgets"]["max_chunk_steps"], 1)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["embodiment"], frozen["max_chunk_steps"]),
                             ("review", "vlabench", "single_arm_ee", 32))
            self.assertIn("checkpoint config.yaml dataloader.num_frames 33, num_frames - 1 = 32 actions per chunk",
                          frozen["max_chunk_steps_source"])
            self.assertEqual((frozen["review"]["task"], frozen["review"]["control_hz"]), (entry["task_name"], 10.0))
            self.assertTrue(frozen["review_control_hz_source"].startswith(
                "oeh_policy.vlabench.CONTROL_HZ = 10, which the VLABench contract requires: VLABench cf588fe "
                "tasks/dm_task.py:25 NUM_SUBSTEPS 100"))
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            # The first call gets the 300 s the released client gives that OpenWAM request; the Model adds 15 s.
            self.assertEqual((frozen["review"]["first_call_extra_seconds"], model_call_seconds(frozen)), (210, 315))
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            native = frozen["vlabench"]
            self.assertEqual((native["track"], native["task_name"], native["episode"]),
                             (entry["track"], entry["task_name"], entry["episode"]))
            self.assertEqual((native["source_commit"], native["tracked_diff_sha256"]),
                             (self.pod["heads"]["vlabench"], hashlib.sha256(b"").hexdigest()))
            self.assertEqual(frozen["native_step_limit"], entry["native_step_limit"])
            workspace = frozen["review_workspace"]  # derived from the pinned files at freeze
            self.assertEqual((workspace["frame"], workspace["base_position"], len(workspace["left_xyz_bounds"])),
                             ("vlabench_world", [0.0, -0.4, 0.78], 3))
            self.assertIn("oeh_policy.vlabench_bounds v1", workspace["bounds_source"])
            prompts = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                             for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(prompts, ["teacher/gate_prompt.md", "vlabench/SKILL.md", "vlabench/task_context.json",
                                       "vlabench/teacher_context.md"])
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             ":".join(str(self.pod["oeh"] / f"python/{name}") for name in ("oeh-plugins", "oeh-eval",
                                                                                          "oeh-policy", "oeh-sdk")))
            self.assertEqual(data["launch_environment"]["OEH_CODEX_HOME"], str(self.pod["campaign"] / "codex-home"))
            compute = data["conditions"][DIRECT]["compute"]
            self.assertEqual((compute["policy_gpu_model"], compute["driver_version"], compute["simulator_version"]),
                             ("NVIDIA L40S", "580.159.04", "VLABench MuJoCo (mujoco 3.2.2, dm-control 1.0.22)"))
            self.assertEqual(self.preflight(Path(case["config"])), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "out/matrix.lock.json")

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.vlabench (B6): the committed campaign compiles through the row (its Provider's
        spec_check once at load, a no-op as the compiler ran none for VLABench there; emit once per case; freeze once
        per review case; no compiler-table entry and no compiler code left), `matrix run`'s load reaches the adapter
        through the row's own switch (the only active row), and what the Model reads is pinned: the frozen review
        block, the 32-row chunk, the teacher inputs, and the teacher files by content. Byte equality with the compiler
        before the move is G1-bench's (scripts/plugin-gates/g1_bench.py)."""
        import collections
        from oeh_eval import matrix_emit, plugins, vlabench_provider
        calls = collections.defaultdict(list)
        emit, freeze, spec_check, enabled = (vlabench_provider.emit, vlabench_provider.freeze,
                                             vlabench_provider.spec_check, vlabench_provider.enabled)

        def spy_spec_check(spec, block, declared, name):
            calls["spec_check"].append((list(declared), name))
            return spec_check(spec, block, declared, name)

        def spy_emit(ctx, case):
            calls["emit"].append((ctx.benchmark, case["case_id"]))
            return emit(ctx, case)

        def spy_freeze(template, output, python):
            calls["freeze"].append(Path(output).parent.name)
            return freeze(template, output, python)

        def spy_enabled(cfg):
            calls["enabled"].append((cfg.get("adapter"), cfg["task_panel"]["case_id"]))
            return enabled(cfg)

        for table in (matrix_emit.EMITTERS, matrix_emit.FREEZERS, matrix_emit.REQUIRED, matrix_emit.OPTIONAL):
            self.assertNotIn("vlabench", table)
        self.assertFalse(hasattr(matrix_emit, "emit_vlabench"))
        with patch.object(vlabench_provider, "spec_check", spy_spec_check), \
                patch.object(vlabench_provider, "emit", spy_emit), \
                patch.object(vlabench_provider, "freeze", spy_freeze):
            lock = self.compile("g6")
            load_spec(self.tmp / "spec.yaml", self.pod["roots"])  # a load alone runs the check too, before any case
        self.assertEqual(calls["spec_check"], [(["direct", "oeh_review"], "vlabench")] * 2)
        self.assertEqual(sorted(calls["emit"]), sorted(("vlabench", case_id) for case_id in POD_CASES))
        self.assertEqual(sorted(calls["freeze"]), sorted(POD_CASES))
        panel = {case["case_id"]: case for case in pod_panel(self.pod["campaign"] / "VLABench")["benchmarks"]
                 ["vlabench"]["cases"]}
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        for case in lock["cases"]:
            entry, path = panel[case["case_id"]], Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), vlabench_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.vlabench"])
            with patch.object(vlabench_provider, "enabled", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(calls["enabled"][-1], ("vlabench", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("vlabench"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], [
                "forward", "wrist", "right", "ee_state", "gripper_command_ledger", "gripper_measured_opening",
                "episode_start_ee_state", "task_instruction", "task_context", "native_step", "openwam_candidate",
                "previous_decision_record"])
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"],
                             case["policy_configs"]["oeh_review"]["sha256"])
            self.assertEqual(frozen["review"], {
                "call_seconds": 90, "control_hz": 10.0, "empty_candidate_holds": 3, "first_call_extra_seconds": 210,
                "hold_reserve_s": 12, "limits": {
                    "correction_max_rotation_rad": 0.35, "correction_max_steps": 5,
                    "correction_max_translation_m": 0.05, "home_max_steps": 32, "home_open_threshold": 0.8,
                    "row_max_rotation_rad": 0.1, "row_max_translation_m": 0.02, "student_max_steps": 32},
                "max_decisions": 0, "task": entry["task_name"], "task_source": f"task panel case {case['case_id']}",
                "teacher": {"api": "codex_app_server", "base_url": "https://api.openai.com/v1",
                            "codex_accounts_file": str(self.accounts), "codex_program": "codex",
                            "context_images": 6, "image_max_edge": 480, "max_attempts": 4, "max_invalid": 6,
                            "max_output_tokens": None, "model": "gpt-6-astra", "prices_usd_per_million": None,
                            "prune_above_tokens": 180000, "reasoning_effort": "xhigh", "request_timeout_s": 150,
                            "retry_delays_s": [5, 15, 30]},
                "teacher_max_wait_s": 900, "turn_seconds": 1800})
            self.assertIn(entry["task_name"], notes)  # the teacher's note for the case's task exists
            keys = ("schema", "mode", "benchmark", "max_chunk_steps", "embodiment")
            self.assertEqual({key: frozen[key] for key in keys},
                             {"schema": "oeh.policy.v1", "mode": "review", "benchmark": "vlabench",
                              "max_chunk_steps": 32, "embodiment": "single_arm_ee"})
            teacher = {name: digest for name, digest in frozen["identity_files"].items() if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(Path(name).parents[1]).as_posix() for name in teacher),
                             ["teacher/gate_prompt.md", "vlabench/SKILL.md", "vlabench/task_context.json",
                              "vlabench/teacher_context.md"])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assertEqual(self.preflight(path), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "g6/matrix.lock.json")
        # The variables the adapter launches every client with (vlabench_emit.CLIENT_SETS) still bound the spec's.
        spec = self.spec("egl", lambda data: data["benchmarks"]["vlabench"].update(
            launch_environment={"MUJOCO_GL": "osmesa"}))
        with self.assertRaisesRegex(CompileError, "launch_environment MUJOCO_GL 'osmesa' contradicts the adapter, "
                                                  "which launches every condition with 'egl'"):
            self.compile("egl", spec=spec, cases=list(POD_CASES)[:1])

    def test_the_chunk_is_derived_from_the_pods_checkpoint_and_deploy_configs(self):
        case = list(POD_CASES)[:1]
        for label, text, error in (
                ("frames-17", "dataloader:\n  num_frames: 17\n", "review: the template's max_chunk_steps 32 is not "
                                                                  "the 16 rows one OpenWAM generation gives"),
                ("no-dataloader", f"model: {CHECKPOINT}\n", "OpenWAM's chunk length is unknown")):
            with self.subTest(label):
                self.checkpoint_config(text)
                with self.assertRaisesRegex(CompileError, error):
                    self.compile(label, cases=case)
        self.checkpoint_config("dataloader:\n  batch_size: 8\n")  # no num_frames: merge_deploy_cfg's default 33
        lock = self.compile("default", cases=case)
        frozen = json.loads(Path(lock["cases"][0]["policy_configs"]["oeh_review"]["path"]).read_text())
        self.assertIn("33, merge_deploy_cfg's default", frozen["max_chunk_steps_source"])
        config = self.pod["campaign"] / "checkpoints" / CHECKPOINT / "config.yaml"
        config.write_text("dataloader:\n  num_frames: 33\n")  # not the config.yaml the observed download lists
        with self.assertRaisesRegex(CompileError, "is not the config.yaml the observed checkpoint download lists"):
            self.compile("edited", cases=case)

    def test_a_first_call_or_a_decision_beyond_the_official_request_timeout_is_refused(self):
        case = list(POD_CASES)[:1]
        spec = self.spec("slow", lambda data: data["review"].update(first_call_extra_seconds=211))
        with self.assertRaisesRegex(CompileError, r"review: call_seconds \+ first_call_extra_seconds = 301 s exceeds "
                                                  r"the released VLABench client's request_timeout 300"):
            self.compile("slow", spec=spec, cases=case)
        spec = self.spec("long", lambda data: data["defaults"].update(decision_seconds=301))
        with self.assertRaisesRegex(CompileError, "decision_seconds 301 exceeds the released VLABench client's "
                                                  "request_timeout 300"):
            self.compile("long", spec=spec, cases=case)

    def test_a_case_the_pinned_checkout_does_not_hold_is_refused(self):
        root = self.pod["campaign"] / "VLABench"

        def case(**changes):
            return lambda cases: cases[0].update(changes)
        for label, edit, error in (
                ("limit", case(native_step_limit=250), "the panel's native_step_limit 250 differs from the pinned "
                                                       "step limit: VLABench .* default 200"),
                ("track", case(track_sha256="0" * 64), "is not the track file the panel was drawn from"),
                ("count", case(track_episodes=4), "lists 3 episodes of select_toy, the panel 4"),
                ("episode", case(episode_config_sha256="0" * 64), r"select_toy\[1\] differs from the panel's "
                                                                  "episode_config_sha256"),
                ("track-5", case(track="track_5_unseen_task"), "ships no frozen episodes")):
            with self.subTest(label):
                write(self.pod["oeh"] / PANEL_NAME, json.dumps(pod_panel(root, edit), indent=2))
                with self.assertRaisesRegex(CompileError, error):
                    self.compile(label, cases=list(POD_CASES)[:1])
        write(self.pod["oeh"] / PANEL_NAME, json.dumps(pod_panel(root), indent=2))
        # A spec that runs a role VLABench has no port for, or names another checkout than the pod's record.
        for label, edit, error in (
                ("fast", lambda data: data["conditions"].append(
                    {"id": "openwam_oeh_fast", "role": "oeh_fast", "display_name": "fast"}),
                 r"VLABench runs the direct and oeh_review conditions only .* not \['oeh_fast'\]"),
                ("root", lambda data: data["benchmarks"]["vlabench"].update(root=str(self.tmp / "elsewhere")),
                 "is not the VLABench checkout oeh-identity.json records")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                self.compile(label, spec=self.spec(label, edit), cases=list(POD_CASES)[:1])

    def test_the_review_settings_only_robodojo_implements_are_refused(self):
        guard = yaml.safe_load(GUARD_SPEC.read_text())["review"]["guard"]
        for label, edit, error in (
                ("guard", lambda data: data["review"].update(guard=guard),
                 "review.guard is calibrated on RoboDojo and not ported to vlabench"),
                ("brain", lambda data: data["review"]["teacher"].update(channel="brain"),
                 "review.teacher.channel brain runs on RoboDojo only; vlabench uses the python channel"),
                ("template", lambda data: data["benchmarks"]["vlabench"].update(templates={}),
                 "benchmarks.vlabench.templates names no review template")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                self.compile(label, spec=self.spec(label, edit), cases=list(POD_CASES)[:1])

    def test_the_adapter_checks_the_review_arm_against_its_frozen_config(self):
        lock = self.compile(cases=list(POD_CASES)[:1])
        path = Path(lock["cases"][0]["config"])
        config = load_config(path)
        review = config.conditions[REVIEW]

        def issues(condition=review):
            changed = dataclasses.replace(config, conditions={**config.conditions, REVIEW: condition})
            return self.preflight(path, changed)[REVIEW]
        self.assertEqual(issues(), [])
        # The registry gates the mode: were VLABench's runtime without review, the frozen config is refused.
        with patch.object(vlabench_adapter, "reviewable", lambda: ("robodojo",)):
            self.assertIn("OEH policy config mode 'review'; VLABench runs OEH review mode only", issues())
        other = dataclasses.replace(review, model={**review.model, "teacher_model_id": "another-model"})
        self.assertTrue(any("teacher_model_id 'another-model' must name the frozen review teacher's model"
                            in item for item in issues(other)))
        bare = dataclasses.replace(review, model={k: v for k, v in review.model.items() if k != "teacher_inputs"})
        self.assertIn("model identity missing teacher_inputs", issues(bare))
        moved = dataclasses.replace(review, configuration={**review.configuration, "configuration_ref": "0" * 64})
        self.assertIn("configuration_ref differs from the frozen OEH policy config's sha256", issues(moved))
        self.accounts.unlink()
        self.assertTrue(any("credential file" in item and "does not exist" in item for item in issues()))


class SpecTest(unittest.TestCase):
    def test_the_review_block_is_robodojos_formal_round_without_its_guard(self):
        spec, guard, robotwin = load_spec(SPEC), load_spec(GUARD_SPEC), load_spec(ROBOTWIN_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        robodojo = {key: value for key, value in guard["review"].items() if key != "guard"}
        self.assertEqual(spec["review"]["teacher"], robodojo["teacher"])  # api, model, effort, logins file, timings
        self.assertEqual(sorted(key for key in robodojo if spec["review"].get(key) != robodojo[key]),
                         ["first_call_extra_seconds"])  # the comment beside it says why
        self.assertEqual(set(spec["review"]), set(robodojo))
        self.assertEqual(spec["review"], robotwin["review"])  # value for value RoboTwin's review study
        # The first call: what the released VLABench client gives one OpenWAM request (the vendored pinned file).
        client = yaml.safe_load((FIXTURES / "OpenWAM/benchmarks/vlabench/policy_config.yml").read_text())
        self.assertEqual(spec["review"]["call_seconds"] + spec["review"]["first_call_extra_seconds"],
                         client["request_timeout"])
        self.assertEqual({key: spec["defaults"][key] for key in ("wall_seconds", "decision_seconds", "compute")},
                         {key: guard["defaults"][key] for key in ("wall_seconds", "decision_seconds", "compute")})
        # Required by the schema; no condition here uses it. The RoboDojo review spec's values, in this checkout.
        self.assertEqual({key: value for key, value in spec["brain"].items() if key != "providers"},
                         {key: value for key, value in guard["brain"].items() if key != "providers"})
        self.assertEqual(spec["brain"]["providers"], f"{spec['roots']['oeh']}/providers/default.yaml")
        block = spec["benchmarks"]["vlabench"]
        self.assertEqual(list(spec["benchmarks"]), ["vlabench"])
        self.assertEqual((block["checkpoint"]["name"], block["checkpoint"]["model_id"]),
                         (CHECKPOINT, f"OpenWAM/{CHECKPOINT}"))
        self.assertFalse({"revision", "file"} & set(block["checkpoint"]))  # what 40_vlabench.sh records decides
        self.assertEqual(block["pins"], PINS)
        self.assertEqual(PINS["vlabench"], vlabench_adapter.PINNED_VLABENCH_COMMIT)
        self.assertEqual((list(block["templates"]), block["control_hz"], block["embodiment"]),
                         (["review"], 10.0, "single_arm_ee"))
        self.assertEqual(block["inputs"]["action_fields"], list(vlabench_adapter.ACTION_FIELDS))
        self.assertEqual(block["inputs"]["action_limits"]["native_action"], "vlabench_ee")
        self.assertEqual(spec["comparisons"][0]["match_on"], ["seed", "actual_layout", "initial_observation_sha256"])
        self.assertEqual(spec["comparisons"][0]["require_equal"], robotwin["comparisons"][0]["require_equal"])
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / TEMPLATE).read_text(encoding="utf-8"))
        self.assertEqual({key: value for key, value in template["review"].items() if key not in ("task", "control_hz")},
                         spec["review"])
        self.assertEqual((template["review"]["control_hz"], template["max_chunk_steps"]), (10.0, 32))
        self.assertEqual(template["model_id"], spec["benchmarks"]["vlabench"]["checkpoint"]["model_id"])
        self.assertEqual((template["decision_seconds"], template["wall_seconds"]),
                         (spec["defaults"]["decision_seconds"], spec["defaults"]["wall_seconds"]))
        # The template's case is the panel's first development case, its step limit the one compile reads.
        native = template["vlabench"]
        first = next(case for case in committed_cases() if case["role"] == "dev")
        self.assertEqual((native["track"], native["task_name"], native["episode"], template["native_step_limit"]),
                         (first["track"], first["task_name"], first["episode"], first["native_step_limit"]))
        self.assertEqual(template["review"]["task"], first["task_name"])
        self.assertEqual(scan([REPO / TEMPLATE]), [])

    def test_both_study_cards_check_offline(self):
        for split, (count, path) in {"dev": (10, DEV), "formal": (65, FORMAL)}.items():
            planned = plan(load_card(CARDS[split]), roots={"oeh": str(REPO)})
            self.assertEqual(planned["errors"], [], split)
            self.assertEqual(planned["cases"], listed(path))
            self.assertEqual(len(planned["cases"]), count)
            self.assertEqual(sorted(planned["tasks"]), sorted(TRACKS))  # the study's strata: the five tracks
            self.assertEqual(planned["arms"], [DIRECT, REVIEW])
            card = planned["card"]
            self.assertEqual(card["study"]["split"], "development" if split == "dev" else "test")
            self.assertEqual(card["expect"]["model"], {"id": CHECKPOINT})
            self.assertEqual(card["expect"]["compute"], {"gpu_model": "NVIDIA L40S", "driver_version": "580.159.04"})
            self.assertEqual(card["budget"]["usd_per_gpu_hour"], 1.09)

    def test_the_determinism_note_says_what_the_case_seed_fixes(self):
        note = DETERMINISM["vlabench"]
        for text in ("MuJoCo", "unseeded `random`", "seeds `random` and `numpy.random` from the case",
                     "PYTHONHASHSEED=0", "not yet observed"):
            self.assertIn(text, note)


class CommittedPanelTest(unittest.TestCase):
    """The committed panel and lists: 65 formal cases (13 per track, every task of each track) and 10 development
    cases (2 per track) on episodes no formal case uses."""

    def setUp(self):
        self.panel = json.loads(PANEL.read_text(encoding="utf-8"))
        self.entry = self.panel["benchmarks"]["vlabench"]
        self.formal = [case for case in self.entry["cases"] if case["role"] == "formal"]
        self.dev = [case for case in self.entry["cases"] if case["role"] == "dev"]
        self.index = json.loads(INDEX.read_text(encoding="utf-8"))

    def test_the_lists_are_the_panels_roles_and_name_its_hash(self):
        digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
        for path, cases in ((FORMAL, self.formal), (DEV, self.dev)):
            self.assertEqual(listed(path), [case["case_id"] for case in cases])
            self.assertIn(f"sha256 {digest}", path.read_text(encoding="utf-8"))
        self.assertEqual((list(self.panel["benchmarks"]), self.entry["status"]), (["vlabench"], "frozen"))
        self.assertEqual((self.panel["panel_id"], len(self.formal), len(self.dev)), ("vlabench_panel65_v1", 65, 10))
        self.assertEqual(self.entry["selection"]["sources"], self.index["sources"])
        self.assertEqual(self.entry["source"]["commit"], PINS["vlabench"])

    def test_every_task_of_every_track_stratified_and_the_development_cases_apart(self):
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        tags = {"track_1_in_distribution": "t1", "track_2_cross_category": "t2", "track_3_common_sense": "t3",
                "track_4_semantic_instruction": "t4", "track_6_unseen_texture": "t6"}
        for track in TRACKS:
            listed_tasks = sorted(self.index["tracks"][track]["episodes_sha256"])
            formal = [case["task_name"] for case in self.formal if case["track"] == track]
            self.assertEqual(sorted(set(formal)), listed_tasks, track)  # every task of the track
            self.assertEqual(len(formal), 13, track)
            self.assertEqual(sorted(formal.count(task) for task in listed_tasks), [1] * 7 + [2] * 3, track)
            dev = [case for case in self.dev if case["track"] == track]
            self.assertEqual(len(dev), 2, track)
            for case in dev:
                used = {item["episode"] for item in self.formal
                        if (item["track"], item["task_name"]) == (track, case["task_name"])}
                self.assertNotIn(case["episode"], used)  # a development case shares a task, never an episode
        self.assertEqual(sorted(notes), sorted({case["task_name"] for case in self.entry["cases"]}))
        self.assertEqual({case["task_name"] for case in self.formal if case["track"] == "track_3_common_sense"} -
                         {case["task_name"] for case in self.formal if case["track"] != "track_3_common_sense"},
                         {"select_nth_largest_poker", "select_unique_type_mahjong"})
        ids = set()
        for case in self.entry["cases"]:
            track, task, episode = case["track"], case["task_name"], case["episode"]
            hashes = self.index["tracks"][track]["episodes_sha256"][task]
            self.assertEqual(case["case_id"], f"{tags[track]}__{task}__e{episode}")
            self.assertEqual((case["domain"], case["n_episodes"], case["native_step_limit"]),
                             (track, 1, self.index["step_limits"][task]))
            self.assertEqual((case["track_episodes"], case["track_sha256"], case["episode_config_sha256"]),
                             (len(hashes), self.index["tracks"][track]["sha256"], hashes[episode]))
            self.assertEqual(case["track_sha256"], self.index["sources"][f"VLABench/configs/evaluation/tracks/"
                                                                         f"{track}.json"])
            self.assertTrue(set(self.index["tracks"][track]["randomness"][task]) <= {"texture", "scale"})
            ids.add(case["case_id"])
        self.assertEqual(len(ids), 75)
        # The pinned step limits: four series set their own, every other task runs the Evaluator's default 200.
        self.assertEqual({task: limit for task, limit in self.index["step_limits"].items() if limit != 200},
                         {"add_condiment": 300, "select_nth_largest_poker": 100, "select_painting": 100,
                          "select_poker": 100})

    def test_the_script_reproduces_the_committed_files_from_the_index_of_the_pinned_files(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = select("--index", str(INDEX), "--out", str(out / "repo"))
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in (PANEL, FORMAL, DEV):
                relative = path.relative_to(REPO)
                self.assertEqual((out / "repo" / relative).read_bytes(), path.read_bytes(), relative)
            # Any other index is refused: the frozen panel or nothing.
            index = json.loads(INDEX.read_text(encoding="utf-8"))
            index["sources"]["VLABench/configs/task_config.json"] = "0" * 64
            write(out / "other.json", json.dumps(index))
            result = select("--index", str(out / "other.json"), "--out", str(out / "other"))
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not the index of the pinned VLABench files", result.stderr)
            self.assertFalse((out / "other").exists())

    def test_the_index_is_the_pinned_checkouts(self):
        root = os.environ.get("OEH_TEST_VLABENCH_ROOT")
        if not root:
            self.skipTest("set OEH_TEST_VLABENCH_ROOT to rebuild the index from the pinned VLABench checkout")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = select("--vlabench", root, "--write-index", str(out / "index.json"), "--out", str(out / "repo"))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((out / "index.json").read_bytes(), INDEX.read_bytes())
            for path in (PANEL, FORMAL, DEV):
                relative = path.relative_to(REPO)
                self.assertEqual((out / "repo" / relative).read_bytes(), path.read_bytes(), relative)


def select(*argv: str) -> subprocess.CompletedProcess:
    # -I: the selection reads an upstream checkout's files; nothing of it may be imported.
    return subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), *argv], capture_output=True, text=True,
                          check=False)


class ReviewTablesTest(unittest.TestCase):
    """A VLABench campaign with a direct and a review arm tabulates role 4 and counts the teacher's calls."""

    def test_vlabench_direct_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = fx.conditions(root)
            review = json.loads(json.dumps(raw[fx.ROLE_IDS["oeh_hybrid"]]))
            review["display_name"] = "OpenWAM reviewed through OEH (review mode)"
            for key in ("gpt_model_id", "gpt_provider", "gpt_inputs"):
                review["model"].pop(key, None)
            # The fixture benchmark's model_call rows name fx.GPT; the arm counts the calls of its own teacher.
            review["model"].update(teacher_model_id=fx.GPT, teacher_inputs=list(VLABENCH_TEACHER_INPUTS))
            specs = fx.parse_conditions({fx.ROLE_IDS["direct"]: raw[fx.ROLE_IDS["direct"]], REVIEW: review})
            comparisons = fx.parse_comparisons([{"id": "direct_vs_oeh_review", "left": fx.ROLE_IDS["direct"],
                                                 "right": REVIEW, "match_on": ["seed", "initial_observation_sha256"],
                                                 "require_equal": ["budgets", "compute"]}], specs)
            source = write(root / "configs/review.json", json.dumps({"fixture": "vlabench"}))
            config = fx.FakeConfig(source, "vlabench", "select_toy", (42,), "development", specs, comparisons,
                                   {fx.ROLE_IDS["direct"]: ok(False), REVIEW: ok(True, codex_calls=2)},
                                   panel_case="t1__select_toy__e42")
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                fx.run_campaign(config, root / "runs/vlabench/case")
            tables = build_tables([root / "runs"])
        table = tables["benchmarks"]["vlabench"]
        self.assertEqual(table["roles_active"], ["direct", "oeh_review"])
        [row] = table["cases"]
        self.assertEqual((row["cells"]["oeh_review"]["codex_calls"], row["cells"]["oeh_review"]["codex_tokens"]),
                         (2, 2000))
        delta = next(d for d in table["deltas"] if d["id"] == "oeh_review-direct" and d["basis"] == "planned")
        self.assertEqual((delta["pairs"], delta["b_only"]), (1, 1))
        text = render_markdown(tables)
        self.assertIn("| 1 Direct | 4 OEH review | Δ 4−1 (p, n) |", text)
        self.assertIn(DETERMINISM["vlabench"], text)


if __name__ == "__main__":
    unittest.main()
