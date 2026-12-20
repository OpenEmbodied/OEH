"""RoboCasa GR1 review: the oeh_review condition's compile, the adapter's checks of the arm, and the run files (spec,
panel, case lists, selection script, study cards, pod stage).

The compile runs against test_matrix's fixture pod, to which `add_robocasa_gr1` adds a robocasa-gr1-tabletop-tasks
checkout of the vendored pinned files (fixtures/robocasa_gr1) with an untracked asset tree and its fingerprint, the
vendored pinned GR1 OpenWAM files committed into the pod's XPolicyLab checkout, the GR1 client env (its robosuite the
vendored pinned 1.5.1 package, which the workspace bounds are derived from), a fixture checkpoint and the pod state,
with the real review template and teacher prompt set. The selection script re-runs on the vendored pinned README and
policy_config.yml and must reproduce the committed panel and case lists byte for byte.
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oeh_eval import benchmarks, robocasa_gr1 as gr1_adapter, robocasa_gr1_matrix
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.matrix_emit import CompileError, model_call_seconds
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.study import load_card, plan
from oeh_eval.tables import DETERMINISM

import robocasa_gr1_fixture as gx
from test_matrix import build_pod, checkpoint, fingerprint, git_commit, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/robocasa-gr1-review-panel72.yaml"
GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml"
TEMPLATE = "python/oeh-policy/examples/robocasa-gr1-review.template.json"
PANEL_NAME = "python/oeh-eval/examples/task-panel-robocasa-gr1-panel72.json"
PANEL = REPO / PANEL_NAME
FORMAL = REPO / "experiments/openwam-gpt-hybrid/robocasa-gr1/formal-cases.txt"
DEV = REPO / "experiments/openwam-gpt-hybrid/robocasa-gr1/dev-cases.txt"
SCRIPT = PACKAGE / "ops/panel/select_robocasa_gr1_panel72.py"
CARDS = {split: PACKAGE / f"examples/study/robocasa-gr1-review-{split}.yaml" for split in ("dev", "formal")}
NOTES = REPO / "python/oeh-policy/oeh_policy/teacher/robocasa_gr1/task_context.json"
STAGE = PACKAGE / "ops/pod/43_robocasa_gr1.sh"
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
CHECKPOINT = "OpenWAM-Alpha-Sim-RoboCasa-GR1"
# The pod resolves and records the HF revision (43_robocasa_gr1.sh); the fixture's stands in for it.
REVISION = "7e1d0c5b2a4f6e8d9c0b1a2f3e4d5c6b7a8f9e0d"
WEIGHTS = "checkpoint_step_20000.safetensors"
SPEC_PINS = yaml.safe_load(SPEC.read_text(encoding="utf-8"))["benchmarks"]["robocasa_gr1"]["pins"]
# One formal and one development case.
CASES = ("PnPBottleToCabinetClose__s148163", "PnPCanToDrawerClose__s243568")
# What the GR1 review teacher is shown (oeh_policy.robocasa_gr1_review): the released client's one view, each hand's
# pose and closure, the waist, the episode-start poses, the task and its notes, the step, OpenWAM's chunk and the
# previous decision's record. No wrist cameras and no gripper ledger: GR1's EEF33 has neither.
TEACHER_INPUTS = ["cam_ego_view", "ee_state", "hand_closure", "waist", "episode_start_ee_state", "task_instruction",
                  "task_context", "native_step", "openwam_candidate", "previous_decision_record"]
ARTICULATED = {"PnPCupToDrawerClose", "PnPPotatoToMicrowaveClose", "PnPMilkToMicrowaveClose",
               "PnPBottleToCabinetClose", "PnPWineToCabinetClose", "PnPCanToDrawerClose"}


def listed(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def panel_cases() -> dict[str, dict]:
    return {case["case_id"]: case
            for case in json.loads(PANEL.read_text(encoding="utf-8"))["benchmarks"]["robocasa_gr1"]["cases"]}


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), "-c", "user.name=OEH Eval Test",
                                    "-c", "user.email=test@example.invalid", *args], text=True).strip()


def add_robocasa_gr1(pod: dict) -> None:
    """The RoboCasa GR1 checkout, assets, OpenWAM files, client env, checkpoint and state a pod's stage 43 leaves.

    The checkout is the vendored pinned files, not the upstream commit, so tests patch the pinned commit to its head.
    The asset tree is written after the commit, untracked, as the download leaves it; the fingerprint covers it."""
    campaign, xpl = pod["campaign"], pod["xpl"]
    root = campaign / "robocasa-gr1-tabletop-tasks"
    shutil.copytree(gx.FIXTURES / "robocasa-gr1-tabletop-tasks", root)
    pod["heads"]["robocasa_gr1"] = git_commit(root)
    write(root / "robocasa/models/assets/objects/fixture/model.xml", "<mujoco model='fixture'/>\n")
    fingerprint(campaign / "robocasa-gr1-asset-fingerprint.json", root / "robocasa/models/assets")
    # The released GR1 client, loop, kinematics, server and deploy files at the XPolicyLab pin, committed on top of
    # the pod's checkout (whose openwam/deploy/server.py is a placeholder).
    shutil.copytree(gx.FIXTURES / "OpenWAM", xpl / "policy/OpenWAM/OpenWAM", dirs_exist_ok=True)
    manifest = json.loads((gx.FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
    git(xpl, "add", "--", *(f"policy/OpenWAM/OpenWAM/{name}" for name in manifest["OpenWAM"]["files"]))
    git(xpl, "commit", "-qm", "fixture: the pinned GR1 OpenWAM files")
    pod["heads"]["xpolicylab"] = git(xpl, "rev-parse", "HEAD")
    pod["identity"]["xpolicylab"]["head"] = pod["heads"]["xpolicylab"]
    sim = campaign / "envs/robocasa-gr1"
    shutil.copytree(gx.FIXTURES / "robosuite/robosuite", sim / robocasa_gr1_matrix.ROBOSUITE)
    write(sim / "bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n').chmod(0o755)
    write(pod["state"] / "pip-freeze-robocasa-gr1.txt", "mujoco==3.2.6\nrobosuite==1.5.1\n")
    pod["identity"]["robocasa_gr1"] = {"root": str(root), "head": pod["heads"]["robocasa_gr1"]}
    pod["identity"]["checkpoints"][CHECKPOINT] = checkpoint(campaign / "checkpoints", CHECKPOINT, REVISION, WEIGHTS)
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))


class ReviewCompileTest(unittest.TestCase):
    """The spec's review condition compiles on the fixture pod into configs the loader and its preflight accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_robocasa_gr1(self.pod)
        from oeh_policy import robocasa_gr1 as policy_gr1
        for module, name in ((gr1_adapter, "PINNED_ROBOCASA_GR1_COMMIT"),
                             (robocasa_gr1_matrix, "PINNED_ROBOCASA_GR1_COMMIT"),
                             (policy_gr1, "ROBOCASA_GR1_COMMIT")):
            patcher = patch.object(module, name, self.pod["heads"]["robocasa_gr1"])  # the fixture checkout is the pin
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in (TEMPLATE, PANEL_NAME):
            shutil.copy(REPO / name, write(self.pod["oeh"] / name, ""))
        self.accounts = write(self.pod["campaign"] / "codex-accounts-astra.txt", "/fixture/codex-login\n")
        # The released checkpoint's training config names the chunk: dataloader.num_frames 33 (OpenWAM fa431ec
        # configs/dataloader/robocasa_gr1.yaml), so 32 actions per generation.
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
        for key in ("robocasa_gr1", "xpolicylab"):
            text = text.replace(SPEC_PINS[key], self.pod["heads"][key])
        text = text.replace("/workspace/oeh-campaign/codex-accounts-astra.txt", str(self.accounts))
        data = yaml.safe_load(text)
        if edit is not None:
            edit(data)
        return write(self.tmp / f"{name}.yaml", yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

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

    def test_review_configs_freeze_the_spec_teacher_the_case_task_the_chunk_and_the_hand_and_waist_rule(self):
        lock = self.compile()
        spec = load_spec(self.tmp / "spec.yaml", self.pod["roots"])
        teacher_model = spec["review"]["teacher"]["model"]
        panel = panel_cases()
        self.assertEqual(sorted(case["case_id"] for case in lock["cases"]), sorted(CASES))
        self.assertEqual(lock["warnings"], [])
        for case in lock["cases"]:
            entry = panel[case["case_id"]]
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), [DIRECT, REVIEW])
            settings = data["benchmark_settings"]
            self.assertEqual((settings["task"], settings["env_id"], data["seeds"], settings["native_step_limit"]),
                             (entry["task"], entry["env_id"], [entry["seed"]], 720))
            self.assertEqual((settings["source_commit"], settings["num_episodes"], settings["client_prefix"]),
                             (self.pod["heads"]["robocasa_gr1"], 1, []))
            self.assertNotIn("tracked_diff_files", settings)  # the asset tree is untracked: the pin is clean
            [assets] = data["assets"]
            self.assertTrue(assets.endswith("robocasa-gr1-asset-fingerprint.json"))
            for condition in data["conditions"].values():
                policy = condition["policy"]
                # The conditions' checkpoint name: the checkpoint and the revision the pod downloaded, as RoboTwin's.
                self.assertEqual(policy["checkpoint_name"], f"{CHECKPOINT}-{REVISION[:7]}")
                self.assertTrue(policy["dir"].endswith("policy/OpenWAM/OpenWAM/benchmarks/robocasa_gr1"))
                self.assertEqual(condition["compute"]["simulator_version"],
                                 "RoboCasa GR1 MuJoCo (mujoco 3.2.6, robosuite 1.5.1)")
                self.assertEqual((condition["compute"]["policy_gpu_model"], condition["compute"]["driver_version"]),
                                 ("NVIDIA L40S", "580.159.04"))
                self.assertEqual(condition["inputs"]["embodiment"], "gr1_eef33")
            model = data["conditions"][REVIEW]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_inputs"]), (teacher_model, TEACHER_INPUTS))
            self.assertEqual(model["teacher_provider"], "Codex app-server (reasoning xhigh)")
            self.assertEqual(model["model_id"], f"OpenWAM/{CHECKPOINT}@{REVISION} reviewed by {teacher_model} "
                                                "through OEH")
            self.assertEqual(data["conditions"][DIRECT]["model"]["model_id"], f"OpenWAM/{CHECKPOINT}@{REVISION}")
            for key in ("gpt_model_id", "codex_weekly_quota_max_percent"):  # no slow brain, no Codex quota gate
                self.assertNotIn(key, model)
            # One native row per official act in both arms: equal budgets, so the pair can match.
            self.assertEqual(data["conditions"][REVIEW]["budgets"], data["conditions"][DIRECT]["budgets"])
            self.assertEqual(data["conditions"][REVIEW]["budgets"]["max_chunk_steps"], 1)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["embodiment"], frozen["max_chunk_steps"]),
                             ("review", "robocasa_gr1", "gr1_eef33", 32))
            self.assertIn("checkpoint config.yaml dataloader.num_frames 33, num_frames - 1 = 32 actions per chunk",
                          frozen["max_chunk_steps_source"])
            self.assertEqual((frozen["review"]["task"], frozen["review"]["control_hz"]), (entry["task"], 20.0))
            self.assertTrue(frozen["review_control_hz_source"].startswith(
                "oeh_policy.robocasa_gr1.CONTROL_HZ, which the RoboCasa GR1 contract requires: "
                "robocasa-gr1-tabletop-tasks 4840e67 robocasa/environments/tabletop/tabletop.py:278"))
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            # The first call gets the 300 s the released client gives that OpenWAM request; the Model adds 15 s.
            self.assertEqual((frozen["review"]["first_call_extra_seconds"], model_call_seconds(frozen)), (210, 315))
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            native = frozen["robocasa_gr1"]
            self.assertEqual((native["task"], native["env_id"], native["seed"]),
                             (entry["task"], entry["env_id"], entry["seed"]))
            self.assertEqual((native["request_timeout"], native["state_dim"], native["action_mode"]), (300, 33, "eef"))
            self.assertEqual(native["checkpoint_file"], str(self.pod["campaign"] / "checkpoints" / CHECKPOINT / WEIGHTS))
            self.assertTrue(native["robosuite_root"].endswith("envs/robocasa-gr1/" + robocasa_gr1_matrix.ROBOSUITE))
            self.assertEqual(frozen["native_step_limit"], entry["native_step_limit"])
            workspace = frozen["review_workspace"]  # derived from the pinned robosuite GR1 model at freeze
            for side in ("left_xyz_bounds", "right_xyz_bounds"):
                self.assertEqual(len(workspace[side]), 3)
            self.assertIn("robots/gr1/robot.xml", workspace["bounds_source"])
            teacher = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                             for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(teacher, ["robocasa_gr1/SKILL.md", "robocasa_gr1/task_context.json",
                                       "robocasa_gr1/teacher_context.md", "teacher/gate_prompt.md"])
            self.assertTrue(any(path.endswith("oeh_policy/robocasa_gr1_entry.py") for path in frozen["identity_files"]))
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             ":".join(str(self.pod["oeh"] / f"python/{name}") for name in ("oeh-plugins", "oeh-eval",
                                                                                          "oeh-policy", "oeh-sdk")))
            self.assertEqual(self.preflight(Path(case["config"])), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "out/matrix.lock.json")

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.robocasa_gr1 (B5): the committed campaign compiles through the row (its Provider's
        spec_check once at load, where matrix.load_spec's own branch ran it before; emit once per case; freeze once per
        review case; no compiler-table entry), `matrix run`'s load reaches the adapter through the row's own switch (the
        only active row), and what the Model reads is pinned: the frozen review block, the 32-row chunk, the teacher
        inputs, and the teacher files by content. Byte equality with the compiler before the move is G1-bench's
        (scripts/plugin-gates/g1_bench.py)."""
        import collections
        from oeh_eval import matrix_emit, plugins, robocasa_gr1_provider
        calls = collections.defaultdict(list)
        emit, freeze, spec_check, enabled = (robocasa_gr1_provider.emit, robocasa_gr1_provider.freeze,
                                             robocasa_gr1_provider.spec_check, robocasa_gr1_provider.enabled)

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
            self.assertNotIn("robocasa_gr1", table)
        with patch.object(robocasa_gr1_provider, "spec_check", spy_spec_check), \
                patch.object(robocasa_gr1_provider, "emit", spy_emit), \
                patch.object(robocasa_gr1_provider, "freeze", spy_freeze):
            lock = self.compile("g6")
            load_spec(self.tmp / "spec.yaml", self.pod["roots"])  # a load alone runs the check too, before any case
        self.assertEqual(calls["spec_check"], [(["direct", "oeh_review"], "robocasa_gr1")] * 2)
        self.assertEqual(sorted(calls["emit"]), sorted(("robocasa_gr1", case_id) for case_id in CASES))
        self.assertEqual(sorted(calls["freeze"]), sorted(CASES))
        panel = panel_cases()
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        for case in lock["cases"]:
            entry, path = panel[case["case_id"]], Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), robocasa_gr1_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.robocasa_gr1"])
            with patch.object(robocasa_gr1_provider, "enabled", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(calls["enabled"][-1], ("robocasa_gr1", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("robocasa_gr1"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], [
                "cam_ego_view", "ee_state", "hand_closure", "waist", "episode_start_ee_state", "task_instruction",
                "task_context", "native_step", "openwam_candidate", "previous_decision_record"])
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"],
                             case["policy_configs"]["oeh_review"]["sha256"])
            self.assertEqual(frozen["review"], {
                "call_seconds": 90, "control_hz": 20.0, "empty_candidate_holds": 3, "first_call_extra_seconds": 210,
                "hold_reserve_s": 12, "limits": {
                    "correction_max_rotation_rad": 0.35, "correction_max_steps": 5,
                    "correction_max_translation_m": 0.05, "home_max_steps": 32, "home_open_threshold": 0.8,
                    "row_max_rotation_rad": 0.1, "row_max_translation_m": 0.02, "student_max_steps": 32},
                "max_decisions": 0, "task": entry["task"], "task_source": f"task panel case {case['case_id']}",
                "teacher": {"api": "codex_app_server", "base_url": "https://api.openai.com/v1",
                            "codex_accounts_file": str(self.accounts), "codex_program": "codex",
                            "context_images": 6, "image_max_edge": 480, "max_attempts": 4, "max_invalid": 6,
                            "max_output_tokens": None, "model": "gpt-6-astra", "prices_usd_per_million": None,
                            "prune_above_tokens": 180000, "reasoning_effort": "xhigh", "request_timeout_s": 150,
                            "retry_delays_s": [5, 15, 30]},
                "teacher_max_wait_s": 900, "turn_seconds": 1800})
            self.assertIn(entry["task"], notes)  # the teacher's note for the case's task exists
            keys = ("schema", "mode", "benchmark", "max_chunk_steps", "embodiment")
            self.assertEqual({key: frozen[key] for key in keys},
                             {"schema": "oeh.policy.v1", "mode": "review", "benchmark": "robocasa_gr1",
                              "max_chunk_steps": 32, "embodiment": "gr1_eef33"})
            teacher = {name: digest for name, digest in frozen["identity_files"].items() if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(Path(name).parents[1]).as_posix() for name in teacher),
                             ["robocasa_gr1/SKILL.md", "robocasa_gr1/task_context.json",
                              "robocasa_gr1/teacher_context.md", "teacher/gate_prompt.md"])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assertEqual(self.preflight(path), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "g6/matrix.lock.json")

    def test_a_checkout_the_asset_download_edited_compiles_as_recorded_with_a_warning(self):
        root = self.pod["campaign"] / "robocasa-gr1-tabletop-tasks"
        init = root / "robocasa/environments/tabletop/__init__.py"
        init.write_text(init.read_text() + "# written beside the downloaded assets\n")
        lock = self.compile(cases=CASES[:1])
        [warning] = lock["warnings"]
        self.assertIn("the RoboCasa GR1 checkout differs from", warning)
        self.assertIn("robocasa/environments/tabletop/__init__.py", warning)
        data = json.loads(Path(lock["cases"][0]["config"]).read_text(encoding="utf-8"))
        settings = data["benchmark_settings"]
        self.assertEqual(settings["tracked_diff_files"], ["robocasa/environments/tabletop/__init__.py"])
        self.assertEqual(settings["tracked_diff_sha256"], gx.tracked_diff(root))
        self.assertEqual(self.preflight(Path(lock["cases"][0]["config"])), {DIRECT: [], REVIEW: []})
        init.write_text(init.read_text() + "# and edited again after the compile\n")
        with self.assertRaisesRegex(ValueError, r"tracked files differ from the frozen tree \(tracked_diff_sha256\)"):
            self.preflight(Path(lock["cases"][0]["config"]))

    def test_the_chunk_is_derived_from_the_pods_checkpoint_and_deploy_configs(self):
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

    def test_the_checkpoint_is_the_one_weight_file_the_observed_download_lists(self):
        directory = self.pod["campaign"] / "checkpoints" / CHECKPOINT
        write(directory / "checkpoint_step_10000.safetensors", b"another weight file")
        with self.assertRaisesRegex(CompileError, "must hold exactly one checkpoint_step_\\*.safetensors listed in"):
            self.compile("two-weights", cases=CASES[:1])
        (directory / "checkpoint_step_10000.safetensors").unlink()
        pinned = self.spec("other-revision", lambda data: data["benchmarks"]["robocasa_gr1"]["checkpoint"].update(
            revision="0" * 40))
        with self.assertRaisesRegex(CompileError, f"{CHECKPOINT} was downloaded at {REVISION}, pinned 0{{40}}"):
            self.compile("other-revision", spec=pinned, cases=CASES[:1])
        labelled = self.spec("labelled", lambda data: data["benchmarks"]["robocasa_gr1"]["checkpoint"].update(
            label="OpenWAM-Alpha-GR1-fixture"))
        lock = self.compile("labelled", spec=labelled, cases=CASES[:1])
        data = json.loads(Path(lock["cases"][0]["config"]).read_text(encoding="utf-8"))
        self.assertEqual({condition["policy"]["checkpoint_name"] for condition in data["conditions"].values()},
                         {"OpenWAM-Alpha-GR1-fixture"})

    def test_a_first_call_beyond_the_released_request_timeout_is_refused(self):
        spec = self.spec("slow", lambda data: data["review"].update(first_call_extra_seconds=211))
        with self.assertRaisesRegex(CompileError, r"review: call_seconds \+ first_call_extra_seconds = 301 s exceeds "
                                                  r"the released RoboCasa GR1 client's request_timeout 300"):
            self.compile("slow", spec=spec, cases=CASES[:1])

    def test_the_spec_check_refuses_what_runs_on_robodojo_only_other_roles_and_a_missing_template(self):
        guard = yaml.safe_load(GUARD_SPEC.read_text())["review"]["guard"]

        def fast(data):
            data["conditions"].append({"id": "openwam_oeh_fast", "role": "oeh_fast", "display_name": "fast"})
        for label, edit, error in (
                ("guard", lambda data: data["review"].update(guard=guard),
                 "benchmarks.robocasa_gr1: review.guard is calibrated on RoboDojo and not ported to robocasa_gr1"),
                ("brain", lambda data: data["review"]["teacher"].update(channel="brain"),
                 "review.teacher.channel brain runs on RoboDojo only"),
                ("fast", fast, r"RoboCasa GR1 runs \['direct', 'oeh_review'\] only, not \['oeh_fast'\]"),
                ("embodiment", lambda data: data["benchmarks"]["robocasa_gr1"].update(embodiment="dual_arm_ee16"),
                 "benchmarks.robocasa_gr1.embodiment must be gr1_eef33"),
                ("template", lambda data: data["benchmarks"]["robocasa_gr1"].update(templates={}),
                 "benchmarks.robocasa_gr1.templates names no review template")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                load_spec(self.spec(label, edit), self.pod["roots"])

    def test_only_the_pinned_checkouts_compile(self):
        with patch.object(robocasa_gr1_matrix, "PINNED_ROBOCASA_GR1_COMMIT", "0" * 40):
            with self.assertRaisesRegex(CompileError, "robocasa_gr1 must be pinned at 0{40}"):
                self.compile("other-pin", cases=CASES[:1])
        other = self.spec("panel-case", lambda data: data["benchmarks"]["robocasa_gr1"].update(
            case_overrides={CASES[0]: {"native_step_limit": 400}}))
        with self.assertRaisesRegex(CompileError, "case_overrides native_step_limit 400 differs from the pinned step "
                                                  "limit"):
            self.compile("override", spec=other, cases=CASES[:1])

    def test_the_adapter_checks_the_review_arm_against_its_frozen_config(self):
        lock = self.compile(cases=CASES[:1])
        path = Path(lock["cases"][0]["config"])
        config = load_config(path)
        review = config.conditions[REVIEW]
        teacher_model = load_spec(SPEC)["review"]["teacher"]["model"]

        def issues(condition=review):
            changed = dataclasses.replace(config, conditions={**config.conditions, REVIEW: condition})
            return self.preflight(path, changed)[REVIEW]
        self.assertEqual(issues(), [])
        # The registry gates the mode: were GR1's runtime without review, the frozen config is refused.
        with patch.object(gr1_adapter, "reviewable", lambda: ("robodojo",)):
            self.assertIn("RoboCasa GR1's OEH condition runs review mode (oeh_policy.robocasa_gr1_review)", issues())
        other = dataclasses.replace(review, model={**review.model, "teacher_model_id": "another-model"})
        self.assertIn(f"model.teacher_model_id 'another-model' must name the frozen review teacher's model "
                      f"{teacher_model!r}", issues(other))
        bare = dataclasses.replace(review, model={k: v for k, v in review.model.items() if k != "teacher_inputs"})
        self.assertIn("model identity missing teacher_inputs", issues(bare))
        self.accounts.unlink()
        self.assertIn(f"the review teacher's credential file {str(self.accounts)!r} does not exist on this host",
                      issues())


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
        # The first call: what the released GR1 client gives one OpenWAM request (the vendored pinned file).
        released = yaml.safe_load((gx.FIXTURES / "OpenWAM/benchmarks/robocasa_gr1/policy_config.yml").read_text())
        self.assertEqual(spec["review"]["call_seconds"] + spec["review"]["first_call_extra_seconds"],
                         released["request_timeout"])
        self.assertEqual({key: spec["defaults"][key] for key in ("wall_seconds", "decision_seconds")},
                         {key: guard["defaults"][key] for key in ("wall_seconds", "decision_seconds")})
        block = spec["benchmarks"]["robocasa_gr1"]
        self.assertEqual(list(spec["benchmarks"]), ["robocasa_gr1"])
        self.assertEqual(block["checkpoint"]["name"], CHECKPOINT)
        self.assertNotIn("revision", block["checkpoint"])  # resolved on the pod and appended to the model id
        self.assertEqual(block["pins"], {"robocasa_gr1": gr1_adapter.PINNED_ROBOCASA_GR1_COMMIT,
                                         "xpolicylab": json.loads((gx.FIXTURES / "MANIFEST.json").read_text())
                                         ["OpenWAM"]["commit"]})
        self.assertEqual((block["embodiment"], block["control_hz"], list(block["templates"])),
                         ("gr1_eef33", 20.0, ["review"]))
        self.assertEqual(block["inputs"]["action_fields"], list(gr1_adapter.EEF33_FIELDS))
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / TEMPLATE).read_text(encoding="utf-8"))
        self.assertEqual({key: value for key, value in template["review"].items() if key not in ("task", "control_hz")},
                         spec["review"])
        self.assertEqual((template["review"]["control_hz"], template["max_chunk_steps"]), (20.0, 32))
        self.assertEqual(template["model_id"].split("@")[0], spec["benchmarks"]["robocasa_gr1"]["checkpoint"]
                         ["model_id"])
        released = yaml.safe_load((gx.FIXTURES / "OpenWAM/benchmarks/robocasa_gr1/policy_config.yml").read_text())
        for key in robocasa_gr1_matrix.CLIENT_KEYS:  # the released client's settings, as the pinned file has them
            self.assertEqual(template["robocasa_gr1"][key], released[key], key)
        self.assertEqual(template["native_step_limit"], released["max_steps"])

    def test_both_study_cards_check_offline(self):
        for split, (count, tasks, path) in {"dev": (12, 12, DEV), "formal": (72, 24, FORMAL)}.items():
            planned = plan(load_card(CARDS[split]), roots={"oeh": str(REPO)})
            self.assertEqual(planned["errors"], [], split)
            self.assertEqual(planned["case_ids"], listed(path))
            self.assertEqual((len(planned["case_ids"]), len(planned["tasks"])), (count, tasks))
            self.assertEqual(planned["arms"], [DIRECT, REVIEW])
            card = planned["card"]
            self.assertEqual(card["study"]["split"], "development" if split == "dev" else "test")
            self.assertEqual(card["expect"]["model"]["id"], CHECKPOINT)
            self.assertEqual(card["expect"]["compute"], {"gpu_model": "NVIDIA L40S", "driver_version": "580.159.04"})
            self.assertEqual(card["budget"]["usd_per_gpu_hour"], 1.09)
            self.assertEqual((card["design"]["tasks"], card["design"]["cases"]), (tasks, count))
            [power] = planned["power"]
            self.assertEqual((power["goal"], power["effect_pp"], power["pairs"]), ("superiority", 20, count))
            self.assertLessEqual(planned["estimate"]["usd"], card["budget"]["max_usd"])
            if split == "formal":
                self.assertGreaterEqual(power["power"], 0.8)
                self.assertEqual(planned["warnings"], [])

    def test_the_determinism_note_says_what_the_seeding_fixes(self):
        note = DETERMINISM["robocasa_gr1"]
        for text in ("MuJoCo", "PYTHONHASHSEED=0", "actual_layout", "not yet observed"):
            self.assertIn(text, note)


class CommittedPanelTest(unittest.TestCase):
    """The committed panel and lists: 72 formal cases (every task 3 times) and 12 development cases, disjoint."""

    def setUp(self):
        self.panel = json.loads(PANEL.read_text(encoding="utf-8"))
        self.entry = self.panel["benchmarks"]["robocasa_gr1"]
        self.formal = [case for case in self.entry["cases"] if case["role"] == "formal"]
        self.dev = [case for case in self.entry["cases"] if case["role"] == "dev"]

    def test_the_lists_are_the_panels_roles_and_name_its_hash(self):
        digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
        for path, cases in ((FORMAL, self.formal), (DEV, self.dev)):
            self.assertEqual(listed(path), [case["case_id"] for case in cases])
            self.assertIn(f"sha256 {digest}", path.read_text(encoding="utf-8"))
        self.assertEqual((list(self.panel["benchmarks"]), self.entry["status"]), (["robocasa_gr1"], "frozen"))
        self.assertEqual((len(self.formal), len(self.dev)), (72, 12))

    def test_every_task_three_times_stratified_and_the_development_cases_apart(self):
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        tasks = list(gr1_adapter.TASKS)
        self.assertEqual(sorted(notes), sorted(tasks))  # the teacher holds a note for every scored task
        self.assertEqual(sorted(case["task"] for case in self.formal), sorted(tasks * 3))
        for case in self.entry["cases"]:
            self.assertEqual((case["domain"], case["env_id"], case["num_episodes"], case["native_step_limit"]),
                             (case["task"], gr1_adapter.env_id(case["task"]), 1, 720))
            self.assertEqual(case["case_id"], f"{case['task']}__s{case['seed']}")
            self.assertEqual(case["family"], "articulated" if case["task"] in ARTICULATED else "posttrain")
        self.assertTrue(all(100000 <= case["seed"] < 200000 for case in self.formal))
        self.assertTrue(all(200000 <= case["seed"] < 300000 for case in self.dev))
        for task in tasks:  # three distinct seeds per task
            self.assertEqual(len({case["seed"] for case in self.formal if case["task"] == task}), 3, task)
        self.assertFalse({case["case_id"] for case in self.formal} & {case["case_id"] for case in self.dev})
        dev_tasks = [case["task"] for case in self.dev]
        self.assertEqual(len(set(dev_tasks)), 12)
        self.assertEqual(sum(task in ARTICULATED for task in dev_tasks), 3)  # half of each family
        self.assertTrue(set(dev_tasks) <= set(tasks))

    def test_the_script_reproduces_the_committed_files_from_the_pinned_sources(self):
        def select(robocasa: Path, out: Path) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, "-B", str(SCRIPT), "--robocasa", str(robocasa), "--openwam",
                                   str(gx.FIXTURES / "OpenWAM"), "--out", str(out)],
                                  capture_output=True, text=True, check=False)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = select(gx.FIXTURES / "robocasa-gr1-tabletop-tasks", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in (PANEL, FORMAL, DEV):
                relative = path.relative_to(REPO)
                self.assertEqual((out / relative).read_bytes(), path.read_bytes(), relative)
            # Any other README is refused: the frozen panel or nothing.
            shutil.copytree(gx.FIXTURES / "robocasa-gr1-tabletop-tasks", out / "robocasa")
            readme = out / "robocasa/README.md"
            readme.write_text(readme.read_text().replace("PnPCupToDrawerClose", "PnPCupToDrawerOpen", 1))
            result = select(out / "robocasa", out / "other")
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not the pinned file", result.stderr)
            self.assertFalse((out / "other").exists())


class PodStageTest(unittest.TestCase):
    """Stage 43 and the pod files name what the registry says a RoboCasa GR1 pod needs."""

    def test_stage_43_is_the_registrys_installer_and_parses(self):
        item = benchmarks.REGISTRY["robocasa_gr1"]
        self.assertEqual((item.sim_env.installer, item.sim_env.requirements, item.sim_env.variable),
                         (STAGE.name, "robocasa_gr1.txt", "ROBOCASA_GR1_PY"))
        self.assertTrue(os.access(STAGE, os.X_OK))
        result = subprocess.run(["bash", "-n", str(STAGE)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        text = STAGE.read_text(encoding="utf-8")
        self.assertIn(PANEL_NAME, text)  # the smoke covers the panel's tasks
        self.assertIn('clone_pin "$ROBOCASA_GR1_PATH"', text)
        self.assertIn("pip-freeze-robocasa-gr1.txt", text)  # the spec's sim_freeze
        self.assertIn("robocasa-gr1-asset-fingerprint.json", text)  # the spec's asset_fingerprint
        run_all = (PACKAGE / "ops/pod/run_all.sh").read_text(encoding="utf-8")
        self.assertRegex(run_all, r"stage 43_robocasa_gr1; GR1_RC=\$\?")
        pins = (PACKAGE / "ops/pod/pins.env").read_text(encoding="utf-8")
        self.assertRegex(pins, rf"(?m)^PIN_ROBOCASA_GR1={gr1_adapter.PINNED_ROBOCASA_GR1_COMMIT}\s")
        self.assertRegex(pins, r"(?m)^PIN_OPENWAM_GR1_CKPT=")
        requirements = (PACKAGE / "ops/envs/robocasa_gr1.txt").read_text(encoding="utf-8")
        self.assertNotRegex(requirements, r"(?m)^tianshou")  # robocasa asks for it; nothing imports it

    def test_stage_35_records_the_gr1_checkout_and_checkpoint_in_the_identity(self):
        text = (PACKAGE / "ops/pod/35_openwam.sh").read_text(encoding="utf-8")
        self.assertIn('out["robocasa_gr1"] = {"root": "$ROBOCASA_GR1_PATH"', text)
        self.assertIn(f'out["checkpoints"]["{CHECKPOINT}"]', text)
        self.assertRegex(STAGE.read_text(encoding="utf-8"), re.escape('identity["robocasa_gr1"] = {"root": root'))


if __name__ == "__main__":
    unittest.main()
