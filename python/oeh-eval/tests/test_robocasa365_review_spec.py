"""RoboCasa365 review: the oeh_review condition's compile, the adapter's checks of the arm, and the run files (spec,
panel, case lists, selection script, study cards).

The compile runs against test_matrix's fixture pod with RoboCasa365 added as 44_robocasa365.sh leaves it: robocasa
and robosuite checkouts of the vendored pinned files (fixtures/robocasa365), OpenWAM's benchmarks/robocasa365 folder,
the env and its freeze, the kitchen asset fingerprint and the checkpoint. It uses the real review template and teacher
prompt set, on panel cases of each target group and both roles. The selection script re-runs on the vendored pinned
files and must reproduce the committed panel and case lists byte for byte.
"""

import collections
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

from oeh_eval import robocasa365 as robocasa365_adapter
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.matrix_emit import CompileError, model_call_seconds
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.robocasa365_emit import TEACHER_INPUTS
from oeh_eval.study import load_card, plan
from oeh_eval.tables import DETERMINISM, build_tables, render_markdown

import fixture_campaigns as fx
from fixture_campaigns import ok
from test_matrix import PINS, build_pod, checkpoint, fingerprint, git_commit, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures/robocasa365"
SPEC = PACKAGE / "examples/matrix/robocasa365-review-panel50.yaml"
ROBOTWIN_SPEC = PACKAGE / "examples/matrix/robotwin-review-panel50.yaml"
GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml"
TEMPLATE = "python/oeh-policy/examples/robocasa365-review.template.json"
PANEL_NAME = "python/oeh-eval/examples/task-panel-robocasa365-panel50.json"
PANEL = REPO / PANEL_NAME
FORMAL = REPO / "experiments/openwam-gpt-hybrid/robocasa365/formal-cases.txt"
DEV = REPO / "experiments/openwam-gpt-hybrid/robocasa365/dev-cases.txt"
SCRIPT = PACKAGE / "ops/panel/select_robocasa365_panel50.py"
CARDS = {split: PACKAGE / f"examples/study/robocasa365-review-{split}.yaml" for split in ("dev", "formal")}
NOTES = REPO / "python/oeh-policy/oeh_policy/teacher/robocasa365/task_context.json"
PINS_ENV = PACKAGE / "ops/pod/pins.env"
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
CHECKPOINT = "OpenWAM-Alpha-Sim-RoboCasa365"
WEIGHTS = "checkpoint_step_30000.safetensors"
REVISION = "5ea1f00d" * 5  # a fixture revision: the pod records whatever the download resolved to
UPSTREAM = {"robocasa365": robocasa365_adapter.PINNED_ROBOCASA_COMMIT,
            "robosuite_rc365": robocasa365_adapter.PINNED_ROBOSUITE_COMMIT}
# Panel cases of each target group and both roles: atomic formal, composite-seen development, composite-unseen formal.
CASES = ("OpenDrawer__s0", "DeliverStraw__s77", "ArrangeBreadBasket__s13")


def listed(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def panel_cases() -> dict[str, dict]:
    return {case["case_id"]: case for case in
            json.loads(PANEL.read_text(encoding="utf-8"))["benchmarks"]["robocasa365"]["cases"]}


def registry() -> dict:
    return robocasa365_adapter.registry_tables(FIXTURES / "robocasa/robocasa/utils/dataset_registry.py")


def pins_env() -> dict[str, str]:
    return {key: value.split("#")[0].strip() for key, _, value in
            (line.partition("=") for line in PINS_ENV.read_text().splitlines()) if key.startswith("PIN_")}


def add_robocasa365(pod: dict) -> None:
    """RoboCasa365 on the fixture pod as 44_robocasa365.sh leaves it: robocasa and robosuite checkouts of the vendored
    pinned files, kitchen assets (untracked, as the downloader leaves them) and their fingerprint, OpenWAM's
    benchmarks/robocasa365 folder in the pod's XPolicyLab (untracked there: the fixture XPolicyLab commit predates it,
    and only its head is pinned), the env and its freeze, the checkpoint, and the identities. The checkouts are not the
    upstream commits, so tests patch the pins to their heads."""
    campaign = pod["campaign"]
    roots = {"robocasa365": campaign / "robocasa365/robocasa", "robosuite_rc365": campaign / "robocasa365/robosuite"}
    shutil.copytree(FIXTURES / "robocasa", roots["robocasa365"])
    shutil.copytree(FIXTURES / "robosuite", roots["robosuite_rc365"])
    for key, root in roots.items():
        pod["heads"][key] = git_commit(root)
        pod["identity"][key] = {"root": str(root), "head": pod["heads"][key]}
    assets = roots["robocasa365"] / "robocasa/models/assets"
    write(assets / "textures/fixture.png", b"fixture kitchen texture")
    fingerprint(campaign / "robocasa365-asset-fingerprint.json", assets)
    shutil.copytree(FIXTURES / "OpenWAM/benchmarks/robocasa365", pod["xpl"] / "policy/OpenWAM/OpenWAM/benchmarks/robocasa365")
    write(campaign / "envs/robocasa365/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n').chmod(0o755)
    write(pod["state"] / "pip-freeze-robocasa365.txt", "mujoco==3.3.1\nnumpy==2.2.5\nwebsockets==15.0.1\n"
          f"-e git+https://github.com/ARISE-Initiative/robosuite.git@{pod['heads']['robosuite_rc365']}#egg=robosuite\n"
          f"-e git+https://github.com/robocasa/robocasa.git@{pod['heads']['robocasa365']}#egg=robocasa\n")
    pod["identity"]["checkpoints"][CHECKPOINT] = checkpoint(campaign / "checkpoints", CHECKPOINT, REVISION, WEIGHTS)
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))


class ReviewCompileTest(unittest.TestCase):
    """The spec's review condition compiles on the fixture pod into configs the loader and its preflight accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_robocasa365(self.pod)
        from oeh_policy import robocasa365 as policy_robocasa365
        for module, name, key in ((robocasa365_adapter, "PINNED_ROBOCASA_COMMIT", "robocasa365"),
                                  (robocasa365_adapter, "PINNED_ROBOSUITE_COMMIT", "robosuite_rc365"),
                                  (policy_robocasa365, "ROBOCASA_COMMIT", "robocasa365"),
                                  (policy_robocasa365, "ROBOSUITE_COMMIT", "robosuite_rc365")):
            patcher = patch.object(module, name, self.pod["heads"][key])  # the fixture checkouts are the pins
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in (TEMPLATE, PANEL_NAME):
            shutil.copy(REPO / name, write(self.pod["oeh"] / name, ""))
        self.accounts = write(self.pod["campaign"] / "codex-accounts-astra.txt", "/fixture/codex-login\n")
        # The released checkpoint's training config names the chunk: dataloader.num_frames 33 (OpenWAM fa431ec
        # configs/dataloader/robocasa365.yaml), so 32 actions per generation.
        self.checkpoint_config(f"model: {CHECKPOINT}\ndataloader:\n  type: robocasa365\n  num_frames: 33\n")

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
        for key, pin in (*UPSTREAM.items(), ("xpolicylab", PINS["xpolicylab"])):
            text = text.replace(pin, self.pod["heads"][key])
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

    def test_review_configs_freeze_the_spec_teacher_the_case_task_horizon_and_chunk(self):
        lock = self.compile()
        spec = load_spec(self.tmp / "spec.yaml", self.pod["roots"])
        panel, tables = panel_cases(), registry()
        self.assertEqual(sorted(case["case_id"] for case in lock["cases"]), sorted(CASES))
        # No revision is pinned yet: every case compiles against the observed download and says so.
        self.assertEqual(len(lock["warnings"]), len(CASES))
        for warning in lock["warnings"]:
            self.assertIn(f"checkpoint {CHECKPOINT} has no pinned revision: compiled against the observed download "
                          f"{REVISION}", warning)
        sources = {Path(name).name for name in lock["sources"]}
        for name in ("dataset_registry.py", "target_tasks.txt", "policy_config.yml", "single_eval.py",
                     "gym_wrapper.py", "robocasa365-asset-fingerprint.json"):
            self.assertIn(name, sources)  # a changed pinned file breaks the lock
        for case in lock["cases"]:
            entry = panel[case["case_id"]]
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), [DIRECT, REVIEW])
            self.assertEqual((data["adapter"], data["seeds"], data["task_panel"]["case_id"]),
                             ("robocasa365", [entry["seed"]], case["case_id"]))
            settings = data["benchmark_settings"]
            self.assertEqual(settings, {"task": entry["task"], "split": "pretrain", "group": entry["group"],
                                        "source_commit": self.pod["heads"]["robocasa365"],
                                        "robosuite_commit": self.pod["heads"]["robosuite_rc365"],
                                        "native_step_limit": tables["horizons"][entry["task"]], "num_trials": 1,
                                        "client_prefix": []})
            model = data["conditions"][REVIEW]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_inputs"]),
                             (spec["review"]["teacher"]["model"], TEACHER_INPUTS))
            self.assertEqual(model["teacher_provider"], "Codex app-server (reasoning xhigh)")
            self.assertEqual(data["conditions"][DIRECT]["model"]["model_id"], f"OpenWAM/{CHECKPOINT}@{REVISION}")
            self.assertTrue(model["model_id"].startswith(f"OpenWAM/{CHECKPOINT}@{REVISION} reviewed by "))
            for key in ("gpt_model_id", "codex_weekly_quota_max_percent"):  # no slow brain, no Codex quota gate
                self.assertNotIn(key, model)
            # One native row per official call in both arms: equal budgets, so the pair can match.
            self.assertEqual(data["conditions"][REVIEW]["budgets"], data["conditions"][DIRECT]["budgets"])
            self.assertEqual(data["conditions"][REVIEW]["budgets"],
                             {"max_chunk_steps": 1, "wall_seconds": 43200, "server_ready_seconds": 1800})
            self.assertEqual(data["conditions"][DIRECT]["policy"]["checkpoint_name"], f"{CHECKPOINT}-{REVISION[:7]}")
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["embodiment"], frozen["max_chunk_steps"]),
                             ("review", "robocasa365", "mobile_arm_eef12", 32))
            self.assertIn("checkpoint config.yaml dataloader.num_frames 33, num_frames - 1 = 32 actions per chunk",
                          frozen["max_chunk_steps_source"])
            self.assertEqual((frozen["review"]["task"], frozen["review"]["control_hz"]), (entry["task"], 20.0))
            self.assertTrue(frozen["review_control_hz_source"].startswith(
                "oeh_policy.robocasa365.CONTROL_HZ = 20, which the RoboCasa365 contract requires: robocasa "))
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            # The first call gets the 300 s the released client gives that OpenWAM request; the Model adds 15 s.
            self.assertEqual((frozen["review"]["first_call_extra_seconds"], model_call_seconds(frozen)), (210, 315))
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            native = frozen["robocasa365"]
            self.assertEqual((native["task"], native["split"], native["seed"]), (entry["task"], "pretrain",
                                                                                 entry["seed"]))
            self.assertEqual(Path(native["checkpoint_file"]).name, WEIGHTS)
            self.assertEqual((frozen["native_step_limit"], frozen["wall_seconds"]), (entry["native_step_limit"], 43200))
            self.assertIn(f"{entry['task']} horizon {entry['native_step_limit']}", frozen["native_step_limit_source"])
            teacher = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                             for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(teacher, ["robocasa365/SKILL.md", "robocasa365/task_context.json",
                                       "robocasa365/teacher_context.md", "teacher/gate_prompt.md"])
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             ":".join(str(self.pod["oeh"] / f"python/{name}") for name in ("oeh-plugins", "oeh-eval",
                                                                                          "oeh-policy", "oeh-sdk")))
            self.assertEqual(self.preflight(Path(case["config"])), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "out/matrix.lock.json")

    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.robocasa365 (B4): the committed campaign compiles through the row (its Provider's
        spec_check once at load, emit once per case, freeze once per review case, and no compiler-table entry),
        `matrix run`'s load reaches the adapter through the row's own switch (the only active row), and what the Model
        reads is pinned: the frozen review block, the 32-row chunk, the teacher inputs, and the teacher files by
        content. Byte equality with the compiler before the move is G1-bench's (scripts/plugin-gates/g1_bench.py)."""
        from oeh_eval import matrix_emit, plugins, robocasa365_provider
        calls = collections.defaultdict(list)
        emit, freeze, spec_check, enabled = (robocasa365_provider.emit, robocasa365_provider.freeze,
                                             robocasa365_provider.spec_check, robocasa365_provider.enabled)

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
            self.assertNotIn("robocasa365", table)
        with patch.object(robocasa365_provider, "spec_check", spy_spec_check), \
                patch.object(robocasa365_provider, "emit", spy_emit), \
                patch.object(robocasa365_provider, "freeze", spy_freeze):
            lock = self.compile("g6")
        self.assertEqual(calls["spec_check"], [(["direct", "oeh_review"], "robocasa365")])
        self.assertEqual(sorted(calls["emit"]), sorted(("robocasa365", case_id) for case_id in CASES))
        self.assertEqual(sorted(calls["freeze"]), sorted(CASES))
        panel = panel_cases()
        notes = json.loads(NOTES.read_text(encoding="utf-8"))
        for case in lock["cases"]:
            entry, path = panel[case["case_id"]], Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), robocasa365_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.robocasa365"])
            with patch.object(robocasa365_provider, "enabled", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(calls["enabled"][-1], ("robocasa365", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("robocasa365"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], [
                "robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right", "ee_state",
                "gripper_command_ledger", "gripper_measured_opening", "mobile_base", "episode_start_ee_state",
                "task_instruction", "task_context", "native_step", "openwam_candidate", "openwam_base_motion",
                "previous_decision_record"])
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
            self.assertIn(entry["task"], notes["notes"])  # the teacher's note for the case's task exists
            keys = ("schema", "mode", "benchmark", "max_chunk_steps", "embodiment")
            self.assertEqual({key: frozen[key] for key in keys},
                             {"schema": "oeh.policy.v1", "mode": "review", "benchmark": "robocasa365",
                              "max_chunk_steps": 32, "embodiment": "mobile_arm_eef12"})
            teacher = {name: digest for name, digest in frozen["identity_files"].items() if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(Path(name).parents[1]).as_posix() for name in teacher),
                             ["robocasa365/SKILL.md", "robocasa365/task_context.json",
                              "robocasa365/teacher_context.md", "teacher/gate_prompt.md"])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assertEqual(self.preflight(path), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "g6/matrix.lock.json")

    def test_a_pinned_checkpoint_revision_must_be_the_download(self):
        def pin(revision):
            return lambda data: data["benchmarks"]["robocasa365"]["checkpoint"].update(
                revision=revision, model_id=f"OpenWAM/{CHECKPOINT}@{revision}")
        lock = self.compile("pinned", spec=self.spec("pinned", pin(REVISION)), cases=CASES[:1])
        self.assertEqual(lock["warnings"], [])
        with self.assertRaisesRegex(CompileError, f"{CHECKPOINT} was downloaded at {REVISION}, pinned 0{{40}}"):
            self.compile("other", spec=self.spec("other", pin("0" * 40)), cases=CASES[:1])
        weights = lambda data: data["benchmarks"]["robocasa365"]["checkpoint"].update(file="checkpoint_step_1.safetensors")
        with self.assertRaisesRegex(CompileError, f"checkpoint.file checkpoint_step_1.safetensors is not the observed "
                                                  f"download's weights {WEIGHTS}"):
            self.compile("weights", spec=self.spec("weights", weights), cases=CASES[:1])

    def test_the_chunk_is_derived_from_the_pods_checkpoint_and_deploy_configs(self):
        for label, text, error in (
                ("frames-17", "dataloader:\n  num_frames: 17\n", "review: the template's max_chunk_steps 32 is not "
                                                                  "the 16 rows one OpenWAM generation gives"),
                ("no-dataloader", f"model: {CHECKPOINT}\n", "OpenWAM's chunk length is unknown")):
            with self.subTest(label):
                self.checkpoint_config(text)
                with self.assertRaisesRegex(CompileError, error):
                    self.compile(label, cases=CASES[:1])
        # deploy.yaml keeping part of each chunk (inference_horizon) shortens it: the template no longer fits.
        self.checkpoint_config("dataloader:\n  num_frames: 33\n")
        deploy = self.pod["xpl"] / "policy/OpenWAM/OpenWAM/configs/deploy.yaml"
        deploy.write_text(deploy.read_text().replace("inference_horizon: null", "inference_horizon: 8"))
        with self.assertRaisesRegex(CompileError, "max_chunk_steps 32 is not the 8 rows .* configs/deploy.yaml "
                                                  "inference_horizon 8"):
            self.compile("horizon", cases=CASES[:1])

    def test_a_first_call_beyond_the_official_request_timeout_is_refused(self):
        spec = self.spec("slow", lambda data: data["review"].update(first_call_extra_seconds=211))
        with self.assertRaisesRegex(CompileError, r"review: call_seconds \+ first_call_extra_seconds = 301 s exceeds "
                                                  r"the official RoboCasa365 client's request_timeout 300"):
            self.compile("slow", spec=spec, cases=CASES[:1])

    def test_the_task_group_and_horizon_are_the_pinned_registrys(self):
        def panel(edit):
            data = json.loads(PANEL.read_text(encoding="utf-8"))
            edit({case["case_id"]: case for case in data["benchmarks"]["robocasa365"]["cases"]}[CASES[0]])
            path = write(self.tmp / "edited-panel.json", json.dumps(data, indent=2))
            return lambda spec: spec.update(panel=str(path))
        for label, edit, error in (
                ("group", lambda case: case.update(group="composite_seen"),
                 "'OpenDrawer' is not one of RoboCasa365's composite_seen target tasks"),
                ("task", lambda case: case.update(task="OpenDrawerFast", domain="OpenDrawerFast"),
                 "'OpenDrawerFast' is not one of RoboCasa365's atomic_seen target tasks"),
                ("limit", lambda case: case.update(native_step_limit=500),
                 "the panel's native_step_limit 500 differs from RoboCasa's horizon: robocasa .* OpenDrawer "
                 "horizon 750"),
                ("split", lambda case: case.update(split="target"), "RoboCasa365 campaigns run 'pretrain'"),
                ("trials", lambda case: case.update(num_trials=50), "RoboCasa365 campaigns run 1")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                self.compile(label, spec=self.spec(label, panel(edit)), cases=CASES[:1])
        knob = lambda data: data["benchmarks"]["robocasa365"].update(native_step_limit=500)
        with self.assertRaisesRegex(CompileError, "benchmarks.robocasa365.native_step_limit 500 differs from "
                                                  "RoboCasa's horizon"):
            self.compile("knob", spec=self.spec("knob", knob), cases=CASES[:1])

    def test_an_unpinned_or_edited_checkout_is_refused(self):
        robocasa = self.pod["campaign"] / "robocasa365/robocasa"
        registry_file = robocasa / "robocasa/utils/dataset_registry.py"
        registry_file.write_text(registry_file.read_text() + "\n# a local edit\n")
        with self.assertRaisesRegex(CompileError, "robocasa365 checkout .* has tracked edits "
                                                  r"\['robocasa/utils/dataset_registry.py'\]"):
            self.compile("edited", cases=CASES[:1])
        subprocess.run(["git", "-C", str(robocasa), "checkout", "-q", "--", "."], check=True)
        with patch.object(robocasa365_adapter, "PINNED_ROBOCASA_COMMIT", UPSTREAM["robocasa365"]):
            with self.assertRaisesRegex(CompileError, "pins.robocasa365 .* is not the commit OpenWAM's "
                                                      "benchmarks/robocasa365/setup_env.sh pins"):
                self.compile("unpinned", cases=CASES[:1])

    def test_the_spec_check_refuses_what_runs_on_robodojo_only_and_other_conditions(self):
        guard = yaml.safe_load(GUARD_SPEC.read_text())["review"]["guard"]

        def fast(data):
            data["conditions"].append({"id": "openwam_oeh_fast", "role": "oeh_fast", "display_name": "fast"})
        for label, edit, error in (
                ("guard", lambda data: data["review"].update(guard=guard),
                 "benchmarks.robocasa365: review.guard is calibrated on RoboDojo and not ported to robocasa365"),
                ("brain", lambda data: data["review"]["teacher"].update(channel="brain"),
                 "review.teacher.channel brain runs on RoboDojo only"),
                ("fast", fast, r"RoboCasa365 runs the direct and oeh_review conditions only .*\['oeh_fast'\]"),
                ("template", lambda data: data["benchmarks"]["robocasa365"].update(templates={}),
                 r"benchmarks.robocasa365.templates names the review template only")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                self.compile(label, spec=self.spec(label, edit), cases=CASES[:1])

    def test_the_adapter_checks_the_review_arm_against_its_frozen_config(self):
        lock = self.compile(cases=CASES[:1])
        path = Path(lock["cases"][0]["config"])
        config = load_config(path)
        review = config.conditions[REVIEW]

        def issues(condition=review):
            changed = dataclasses.replace(config, conditions={**config.conditions, REVIEW: condition})
            return self.preflight(path, changed)[REVIEW]
        self.assertEqual(issues(), [])
        # The registry gates the mode: were RoboCasa365's runtime without review, the frozen config is refused.
        with patch.object(robocasa365_adapter, "reviewable", lambda: ("robodojo",)):
            self.assertIn("OEH policy config mode 'review'; RoboCasa365 runs OEH's review mode only, where the "
                          "registry marks it reviewable", issues())
        other = dataclasses.replace(review, model={**review.model, "teacher_model_id": "another-model"})
        self.assertTrue(any("teacher_model_id 'another-model' must name the frozen review teacher's model" in item
                            for item in issues(other)))
        bare = dataclasses.replace(review, model={k: v for k, v in review.model.items() if k != "teacher_inputs"})
        self.assertIn("model identity missing teacher_inputs", issues(bare))
        self.accounts.unlink()
        self.assertTrue(any("credential file" in item and "does not exist" in item for item in issues()))


class SpecTest(unittest.TestCase):
    def test_the_review_block_is_robotwins_value_for_value(self):
        spec, robotwin = load_spec(SPEC), load_spec(ROBOTWIN_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        self.assertEqual(spec["review"], robotwin["review"])  # teacher, logins file, timings
        self.assertEqual((spec["brain"], spec["escalation"]), (robotwin["brain"], robotwin["escalation"]))
        # The first call: what the released RoboCasa365 client gives one OpenWAM request (the vendored pinned file).
        client = yaml.safe_load((FIXTURES / "OpenWAM/benchmarks/robocasa365/policy_config.yml").read_text())
        self.assertEqual(spec["review"]["call_seconds"] + spec["review"]["first_call_extra_seconds"],
                         client["request_timeout"])
        self.assertEqual(spec["defaults"]["decision_seconds"], robotwin["defaults"]["decision_seconds"])
        self.assertEqual(spec["defaults"]["wall_seconds"], 2 * robotwin["defaults"]["wall_seconds"])  # see its comment
        self.assertEqual(spec["comparisons"], robotwin["comparisons"])
        block = spec["benchmarks"]["robocasa365"]
        self.assertEqual(list(spec["benchmarks"]), ["robocasa365"])
        self.assertEqual((block["checkpoint"]["name"], block["checkpoint"]["model_id"]),
                         (CHECKPOINT, f"OpenWAM/{CHECKPOINT}"))
        self.assertNotIn("revision", block["checkpoint"])  # not yet verified: the pod records it (44_robocasa365.sh)
        pins = pins_env()
        self.assertEqual(block["pins"], {"robocasa365": pins["PIN_ROBOCASA365"],
                                         "robosuite_rc365": pins["PIN_ROBOSUITE_RC365"], "xpolicylab": pins["PIN_XPL"]})
        self.assertEqual(block["pins"], {**UPSTREAM, "xpolicylab": PINS["xpolicylab"]})
        self.assertEqual(list(block["templates"]), ["review"])
        self.assertEqual((block["control_hz"], block["embodiment"]), (20.0, "mobile_arm_eef12"))
        self.assertEqual(block["inputs"]["action_fields"], list(robocasa365_adapter.ACTION_FIELDS))
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / TEMPLATE).read_text(encoding="utf-8"))
        self.assertEqual({key: value for key, value in template["review"].items() if key not in ("task", "control_hz")},
                         spec["review"])
        self.assertEqual((template["review"]["control_hz"], template["max_chunk_steps"]), (20.0, 32))
        self.assertEqual(template["model_id"], spec["benchmarks"]["robocasa365"]["checkpoint"]["model_id"])

    def test_both_study_cards_check_offline_and_size_the_formal_round(self):
        for split, (count, tasks, path) in {"dev": (12, 12, DEV), "formal": (100, 50, FORMAL)}.items():
            planned = plan(load_card(CARDS[split]), roots={"oeh": str(REPO)})
            card = planned["card"]
            self.assertEqual(planned["errors"], [], split)
            self.assertEqual(planned["cases"], listed(path))
            self.assertEqual((len(planned["cases"]), len(planned["tasks"])), (count, tasks))
            self.assertEqual(set(planned["tasks"].values()), {count // tasks})  # every task weighs the same
            self.assertEqual(planned["arms"], [DIRECT, REVIEW])
            self.assertEqual(card["study"]["split"], "development" if split == "dev" else "test")
            self.assertEqual(card["expect"]["model"], {"id": CHECKPOINT})
            self.assertEqual(card["expect"]["compute"], {"gpu_model": "NVIDIA L40S", "driver_version": "580.159.04"})
            self.assertEqual(card["budget"]["usd_per_gpu_hour"], 1.09)
            self.assertLessEqual(planned["estimate"]["usd"], card["budget"]["max_usd"])
            self.assertLessEqual(planned["estimate"]["wall_hours"], card["budget"]["max_runner_hours"])
        [line] = plan(load_card(CARDS["formal"]), roots={"oeh": str(REPO)})["power"]
        self.assertEqual((line["goal"], line["effect_pp"], line["assumed_loss_pp"], line["pairs"]),
                         ("superiority", 20, 12.5, 100))
        self.assertGreaterEqual(line["power"], 0.8)
        self.assertLessEqual(line["pairs_needed"], 100)

    def test_the_determinism_note_says_what_a_pair_matches_on(self):
        note = DETERMINISM["robocasa365"]
        for text in ("env.reset(seed)", "layout and style", "`actual_layout`", "byte-identical initial observation",
                     "not yet observed"):
            self.assertIn(text, note)


class CommittedPanelTest(unittest.TestCase):
    """The committed panel and lists: 100 formal cases (every target task on two official seeds) and 12 development
    cases on seeds outside the official block."""

    def setUp(self):
        self.panel = json.loads(PANEL.read_text(encoding="utf-8"))
        self.entry = self.panel["benchmarks"]["robocasa365"]
        self.formal = [case for case in self.entry["cases"] if case["role"] == "formal"]
        self.dev = [case for case in self.entry["cases"] if case["role"] == "dev"]

    def test_the_lists_are_the_panels_roles_and_name_its_hash(self):
        digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
        for path, cases in ((FORMAL, self.formal), (DEV, self.dev)):
            self.assertEqual(listed(path), [case["case_id"] for case in cases])
            self.assertIn(f"sha256 {digest}", path.read_text(encoding="utf-8"))
        self.assertEqual((list(self.panel["benchmarks"]), self.entry["status"]), (["robocasa365"], "frozen"))
        self.assertEqual((len(self.formal), len(self.dev)), (100, 12))

    def test_every_target_task_twice_on_official_seeds_and_the_development_cases_apart(self):
        tables = registry()
        groups = {task: group for group, tasks in tables["targets"].items() for task in tasks}
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        self.assertEqual(collections.Counter(case["task"] for case in self.formal), {task: 2 for task in groups})
        self.assertEqual(sorted(groups), sorted(notes))  # the teacher holds a note for every scored task
        for case in self.entry["cases"]:
            self.assertEqual({key: case[key] for key in ("domain", "group", "split", "num_trials", "native_step_limit")},
                             {"domain": case["task"], "group": groups[case["task"]], "split": "pretrain",
                              "num_trials": 1, "native_step_limit": tables["horizons"][case["task"]]})
            self.assertEqual(case["case_id"], f"{case['task']}__s{case['seed']}")
        # Formal: the official rollouts' native seeds (policy_config.yml seed 0 + 0..49), two distinct per task.
        for task in groups:
            seeds = [case["seed"] for case in self.formal if case["task"] == task]
            self.assertTrue(len(set(seeds)) == 2 and all(0 <= seed < 50 for seed in seeds), (task, seeds))
        self.assertEqual(collections.Counter(case["group"] for case in self.formal),
                         {"atomic_seen": 36, "composite_seen": 32, "composite_unseen": 32})
        # Development: 4 tasks per group, each on a seed outside the official block; never a formal case.
        self.assertEqual(collections.Counter(case["group"] for case in self.dev),
                         {"atomic_seen": 4, "composite_seen": 4, "composite_unseen": 4})
        self.assertEqual(len({case["task"] for case in self.dev}), 12)
        self.assertTrue(all(50 <= case["seed"] < 100 for case in self.dev))
        self.assertFalse({case["case_id"] for case in self.formal} & {case["case_id"] for case in self.dev})
        self.assertTrue({case["task"] for case in self.dev} <= {case["task"] for case in self.formal})
        official = [line.strip() for line in (FIXTURES / "OpenWAM/benchmarks/robocasa365/target_tasks.txt")
                    .read_text().splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual(sorted(official), sorted(groups))

    def test_the_script_reproduces_the_committed_files_from_the_pinned_sources(self):
        def select(robocasa: Path, out: Path) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, "-B", str(SCRIPT), "--robocasa", str(robocasa), "--openwam",
                                   str(FIXTURES / "OpenWAM"), "--out", str(out)],
                                  capture_output=True, text=True, check=False)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = select(FIXTURES / "robocasa", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in (PANEL, FORMAL, DEV):
                relative = path.relative_to(REPO)
                self.assertEqual((out / relative).read_bytes(), path.read_bytes(), relative)
            # Any other registry is refused: the frozen panel or nothing.
            shutil.copytree(FIXTURES / "robocasa", out / "robocasa")
            registry_file = out / "robocasa/robocasa/utils/dataset_registry.py"
            registry_file.write_text(registry_file.read_text().replace("horizon=750", "horizon=500", 1))
            result = select(out / "robocasa", out / "other")
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not the pinned file", result.stderr)
            self.assertFalse((out / "other").exists())


class ReviewTablesTest(unittest.TestCase):
    """A RoboCasa365 campaign with a direct and a review arm tabulates role 4 and counts the teacher's calls."""

    def test_robocasa365_direct_and_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = fx.conditions(root)
            review = json.loads(json.dumps(raw[fx.ROLE_IDS["oeh_hybrid"]]))
            review["display_name"] = load_spec(SPEC)["conditions"][1]["display_name"]
            for key in ("gpt_model_id", "gpt_provider", "gpt_inputs"):
                review["model"].pop(key, None)
            # The fixture benchmark's model_call rows name fx.GPT; the arm counts the calls of its own teacher.
            review["model"].update(teacher_model_id=fx.GPT, teacher_inputs=list(TEACHER_INPUTS))
            specs = fx.parse_conditions({fx.ROLE_IDS["direct"]: raw[fx.ROLE_IDS["direct"]], REVIEW: review})
            comparisons = fx.parse_comparisons([{"id": "direct_vs_oeh_review", "left": fx.ROLE_IDS["direct"],
                                                 "right": REVIEW, "match_on": ["seed", "initial_observation_sha256"],
                                                 "require_equal": ["budgets", "compute"]}], specs)
            source = write(root / "configs/review.json", json.dumps({"fixture": "robocasa365"}))
            config = fx.FakeConfig(source, "robocasa365", "OpenDrawer", (0,), "development", specs, comparisons,
                                   {fx.ROLE_IDS["direct"]: ok(False), REVIEW: ok(True, codex_calls=3)},
                                   panel_case="OpenDrawer__s0")
            with patch("oeh_eval.campaign._run_command", side_effect=fx.fake_benchmark):
                fx.run_campaign(config, root / "runs/robocasa365/case")
            tables = build_tables([root / "runs"])
        table = tables["benchmarks"]["robocasa365"]
        self.assertEqual(table["roles_active"], ["direct", "oeh_review"])
        [row] = table["cases"]
        self.assertEqual((row["cells"]["oeh_review"]["codex_calls"], row["cells"]["oeh_review"]["codex_tokens"]),
                         (3, 3000))
        delta = next(d for d in table["deltas"] if d["id"] == "oeh_review-direct" and d["basis"] == "planned")
        self.assertEqual((delta["pairs"], delta["b_only"]), (1, 1))
        text = render_markdown(tables)
        self.assertIn("RoboCasa365", text)
        self.assertIn("| 1 Direct | 4 OEH review | Δ 4−1 (p, n) |", text)
        self.assertIn(DETERMINISM["robocasa365"], text)


if __name__ == "__main__":
    unittest.main()
