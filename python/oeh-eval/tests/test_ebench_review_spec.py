"""EBench review: the spec's compile on a fixture pod, what the adapter and the policy contract accept of it, and the
run files (selection script, panel, case lists, study cards).

The compile runs against test_matrix's fixture pod with an EBench layer (add_ebench): ebench_fixture.py's GenManip and
genmanip-client stand-in checkouts (GenManip publishes no license, so none of its files is vendored), holding the
compiled cases' task files as the committed instance listing records them and a recorded layout per case; a fixture
EBench checkout; the vendored pinned OpenWAM files (fixtures/ebench/OpenWAM) committed into the fixture XPolicyLab; the
checkpoint, envs, freezes and asset fingerprint; the real review template and teacher prompt set. The fixture checkouts
are not the upstream commits, so the tests patch the pins to their heads. The selection script re-runs on the
committed instance listing and must reproduce the committed panel and case lists byte for byte.
"""

import dataclasses
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oeh_eval import ebench as ebench_adapter
from oeh_eval.contracts import AttemptPlan
from oeh_eval.credentials import scan
from oeh_eval.matrix import compile_matrix, load_spec, verify_lock
from oeh_eval.ebench_emit import TEACHER_INPUTS as EBENCH_TEACHER_INPUTS
from oeh_eval.matrix_emit import CompileError
from oeh_eval.record import sha_file
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.study import load_card, plan
from oeh_eval.tables import DETERMINISM

import ebench_fixture as efx
from test_matrix import build_pod, checkpoint, git_commit, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/ebench-review-panel50.yaml"
# The logins file the spec names (a path, never a credential); the fixture pod gets one under the same name.
ACCOUNTS = yaml.safe_load(SPEC.read_text(encoding="utf-8"))["review"]["teacher"]["codex_accounts_file"]
ROBOTWIN_SPEC = PACKAGE / "examples/matrix/robotwin-review-panel50.yaml"
TEMPLATE = "python/oeh-policy/examples/ebench-review.template.json"
PANEL_NAME = "python/oeh-eval/examples/task-panel-ebench-panel50.json"
PANEL = REPO / PANEL_NAME
LISTING = PACKAGE / "ops/panel/ebench-generalist-instances-1958e37.json"
FORMAL = REPO / "experiments/openwam-gpt-hybrid/ebench/formal-cases.txt"
DEV = REPO / "experiments/openwam-gpt-hybrid/ebench/dev-cases.txt"
SCRIPT = PACKAGE / "ops/panel/select_ebench_panel50.py"
CARDS = {split: PACKAGE / f"examples/study/ebench-review-{split}.yaml" for split in ("dev", "formal")}
NOTES = REPO / "python/oeh-policy/oeh_policy/teacher/ebench/task_context.json"
PINS_ENV = PACKAGE / "ops/pod/pins.env"
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
CHECKPOINT = "OpenWAM-Alpha-Sim-EBench"
PINS = {"genmanip": "1958e3781e4fb1921d1834b658b295e3660899ab", "ebench": "355fe56d17eee77c659df5cdda980b205bdba3ce",
        "genmanip_client": "7a4b7aa07961a146d47763b08eff2e62fb9c4e8f",
        "xpolicylab": "fa431ecd893ee706883e64fe5fe1464ec8cd928d"}
# One case per category: a mobile pick-and-place development case (30 Hz), a table-top formal case (the files that
# set physics_dt 1/60) and a long-horizon formal case (5000 native steps).
CASES = ("apple_to_fruit_bowl__val_train__002", "install_gear__test_mini__006", "bottle__test_mini__005")
# The spec pins no HF revision yet (the pod records the one it downloads); the fixture download has this one.
REVISION = "5e1f0c9ab3d24e7f8a6b1c2d3e4f5a6b7c8d9e0f"
# The released checkpoint's training config names the chunk: dataloader.num_frames 33 (OpenWAM fa431ec
# configs/dataloader/ebench.yaml), so 32 actions per generation; the bridge verifies the other three fields.
CHECKPOINT_CONFIG = "dataloader:\n  type: ebench\n  action_mode: eef\n  unify_action: true\n  num_frames: 33\n"
SIM_FREEZE = "isaacsim==4.1.0.0\nnvidia-curobo==0.7.8\ntorch==2.4.0+cu121\n"
BRIDGE_FREEZE = ("genmanip-client @ file:///workspace/oeh-campaign/EBench/third_party/genmanip-client\n"
                 "PyTurboJPEG==2.2.0\nwebsockets==15.0.1\n")


def listed(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]


def panel_cases() -> dict[str, dict]:
    return {case["case_id"]: case for case in json.loads(PANEL.read_text(encoding="utf-8"))["benchmarks"]["ebench"]
            ["cases"]}


def listing() -> dict:
    return json.loads(LISTING.read_text(encoding="utf-8"))


def add_ebench(pod: dict, cases=CASES) -> None:
    """GenManip, EBench and genmanip-client checkouts holding `cases`' task files and layouts, the vendored pinned
    OpenWAM files committed into XPolicyLab, the checkpoint, envs, freezes and asset fingerprint, and their identities
    in state/ as ops/pod/45_ebench.sh records them."""
    campaign, state = pod["campaign"], pod["state"]
    host = efx.build(campaign.parent / "ebench-fixture")
    genmanip = campaign / "GenManip"
    shutil.copytree(host.genmanip, genmanip, symlinks=True)
    data = listing()
    files = {item["config_path"]: item for item in data["task_files"]}
    panel = panel_cases()
    for case_id in cases:
        case = panel[case_id]
        item = files[case["config_path"]]
        explicit = None if item["physics_dt"] == data["default_physics_dt"] else item["physics_dt"]
        write(genmanip / "configs/tasks" / f"{item['config_path']}.yml",
              efx.task_file(item["task_name"], item["num_test"], item["num_steps"], explicit))
        write(genmanip / "saved/tasks" / item["task_name"] / case["genmanip_seed"] / "meta_info.pkl",
              efx.meta_info(f"Fixture instruction of {case_id}.", case["genmanip_seed"]))
    pod["heads"]["genmanip"] = git_commit(genmanip)
    ebench = campaign / "EBench"
    write(ebench / "README.md", "Fixture EBench checkout: docs and scripts; genmanip-client is its submodule.\n")
    pod["heads"]["ebench"] = git_commit(ebench)
    client = ebench / "third_party/genmanip-client"
    shutil.copytree(host.client, client, symlinks=True)
    pod["heads"]["genmanip_client"] = host.client_commit
    shutil.copytree(efx.FIXTURES / "OpenWAM", pod["xpl"] / "policy/OpenWAM/OpenWAM", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    pod["heads"]["xpolicylab"] = git_commit(pod["xpl"])
    efx.env_prefix(campaign / "envs/genmanip", sys.executable)
    efx.env_prefix(campaign / "envs/ebench", sys.executable, pythonpath=(client / "src",))
    write(state / "pip-freeze-genmanip.txt", SIM_FREEZE)
    write(state / "pip-freeze-ebench.txt", BRIDGE_FREEZE)
    subprocess.run([sys.executable, str(PACKAGE / "ops/fingerprint_assets.py"),
                    str(campaign / "ebench-asset-fingerprint.json"), str(genmanip / "saved/assets"),
                    str(genmanip / "saved/tasks")], check=True, capture_output=True)
    for key, root in (("genmanip", genmanip), ("ebench", ebench), ("genmanip_client", client),
                      ("xpolicylab", pod["xpl"])):
        pod["identity"][key] = {"root": str(root), "head": pod["heads"][key]}
    pod["identity"]["checkpoints"][CHECKPOINT] = checkpoint(campaign / "checkpoints", CHECKPOINT, REVISION,
                                                            efx.WEIGHTS)
    write(state / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    for name in (TEMPLATE, PANEL_NAME):
        shutil.copy(REPO / name, write(pod["oeh"] / name, ""))


class ReviewCompileTest(unittest.TestCase):
    """The spec compiles on the fixture pod into configs the loader, its preflight and the policy contract accept."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        add_ebench(self.pod)
        from oeh_policy import ebench as policy_ebench
        heads = self.pod["heads"]
        for module, name, value in ((ebench_adapter, "PINNED_GENMANIP_COMMIT", heads["genmanip"]),
                                    (ebench_adapter, "PINNED_CLIENT_COMMIT", heads["genmanip_client"]),
                                    (policy_ebench, "GENMANIP_COMMIT", heads["genmanip"])):
            patcher = patch.object(module, name, value)  # the fixture checkouts are the pins
            patcher.start()
            self.addCleanup(patcher.stop)
        self.accounts = write(self.pod["campaign"] / Path(ACCOUNTS).name, "/fixture/codex-login\n")
        self.checkpoint_config(CHECKPOINT_CONFIG)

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
        for key, pin in PINS.items():
            text = text.replace(pin, self.pod["heads"][key])
        text = text.replace(ACCOUNTS, str(self.accounts))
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

    def test_review_configs_freeze_the_spec_teacher_and_the_case_task_rate_chunk_and_layout(self):
        lock = self.compile()
        spec = load_spec(self.tmp / "spec.yaml", self.pod["roots"])
        panel = panel_cases()
        genmanip = self.pod["campaign"] / "GenManip"
        self.assertEqual(sorted(case["case_id"] for case in lock["cases"]), sorted(CASES))
        self.assertEqual(lock["warnings"], [])
        rates = {}
        for case in lock["cases"]:
            entry = panel[case["case_id"]]
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual((data["adapter"], list(data["conditions"]), data["seeds"]),
                             ("ebench", [DIRECT, REVIEW], [entry["seed"]]))
            settings = data["benchmark_settings"]
            layout = genmanip / "saved/tasks" / entry["task_name"] / entry["genmanip_seed"] / "meta_info.pkl"
            self.assertEqual({key: settings[key] for key in ("config_path", "task_name", "genmanip_seed",
                                                             "native_step_limit", "physics_dt")},
                             {key: entry[key] for key in ("config_path", "task_name", "genmanip_seed",
                                                          "native_step_limit", "physics_dt")})
            self.assertEqual((settings["source_commit"], settings["meta_info_sha256"], settings["request_timeout"]),
                             (self.pod["heads"]["genmanip"], sha_file(layout), 300.0))
            self.assertEqual(settings["genmanip_environment"],
                             {"LD_LIBRARY_PATH": str(self.pod["campaign"] / "envs/turbojpeg/oeh-lib")})
            self.assertEqual(lock["sources"][str(layout)], sha_file(layout))  # a changed layout breaks the lock
            # The teacher is the spec's (the RoboTwin review study's) and reads the EBench packet; no slow brain.
            model = data["conditions"][REVIEW]["model"]
            self.assertEqual((model["teacher_model_id"], model["teacher_inputs"]),
                             (spec["review"]["teacher"]["model"], EBENCH_TEACHER_INPUTS))
            self.assertEqual(model["teacher_provider"], "Codex app-server (reasoning xhigh)")
            self.assertEqual(model["model_id"].split(" reviewed by ")[0], f"OpenWAM/{CHECKPOINT}@{REVISION}")
            for key in ("gpt_model_id", "codex_weekly_quota_max_percent"):
                self.assertNotIn(key, model)
            self.assertNotIn("teacher_model_id", data["conditions"][DIRECT]["model"])
            # One native row per bridge call in both arms, the same envs, checkpoint and compute: the pair can match.
            for key in ("budgets", "compute", "inputs"):
                self.assertEqual(data["conditions"][REVIEW][key], data["conditions"][DIRECT][key], key)
            self.assertEqual(data["conditions"][REVIEW]["budgets"],
                             {"max_chunk_steps": 1, "wall_seconds": 21600, "server_ready_seconds": 1800})
            compute = data["conditions"][DIRECT]["compute"]
            self.assertEqual((compute["policy_gpu_model"], compute["driver_version"], compute["simulator_version"]),
                             ("NVIDIA L40S", "580.159.04",
                              "GenManip Isaac Sim 4.1 (isaacsim 4.1.0.0, nvidia-curobo 0.7.8, torch 2.4.0+cu121)"))
            self.assertEqual(compute["bridge_env_identity"],
                             "pip-freeze-sha256:" + sha_file(self.pod["state"] / "pip-freeze-ebench.txt"))
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual((frozen["mode"], frozen["benchmark"], frozen["max_chunk_steps"]), ("review", "ebench", 32))
            self.assertIn("checkpoint config.yaml dataloader.num_frames 33, num_frames - 1 = 32 actions per chunk",
                          frozen["max_chunk_steps_source"])
            # The prompt set's key and the case's own control rate: one native step is one physics step.
            self.assertEqual((frozen["review"]["task"], frozen["review"]["control_hz"]),
                             (entry["family"], 1 / entry["physics_dt"]))
            rates[entry["category"]] = round(frozen["review"]["control_hz"], 3)
            self.assertIn(f"configs/tasks/{entry['config_path']}.yml", frozen["review_control_hz_source"])
            self.assertIn(case["case_id"], frozen["review"]["task_source"])
            for key, value in spec["review"].items():
                self.assertEqual(frozen["review"][key] if key != "teacher" else
                                 {k: frozen["review"]["teacher"][k] for k in value}, value, key)
            for key in ("brain", "escalation", "primitives", "first_decision_seconds"):
                self.assertNotIn(key, frozen)
            native = frozen["ebench"]
            self.assertEqual((native["config_path"], native["task_name"], native["seed"], native["physics_dt"],
                              native["send_state"]),
                             (entry["config_path"], entry["task_name"], entry["genmanip_seed"], entry["physics_dt"],
                              True))
            self.assertEqual((native["source_commit"], frozen["native_step_limit"]),
                             (self.pod["heads"]["genmanip"], entry["native_step_limit"]))
            workspace = frozen["review_workspace"]
            self.assertEqual((workspace["frame"], workspace["quaternion"]), ("ebench_arm_base", "wxyz"))
            for side in ("left_xyz_bounds", "right_xyz_bounds"):  # derived from the pinned files at freeze
                self.assertEqual(len(workspace[side]), 3)
            teacher = sorted(Path(path).relative_to(Path(path).parents[1]).as_posix()
                             for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path)
            self.assertEqual(teacher, ["ebench/SKILL.md", "ebench/task_context.json", "ebench/teacher_context.md",
                                       "teacher/gate_prompt.md"])
            self.assertEqual(data["launch_environment"]["PYTHONPATH"],
                             ":".join(str(self.pod["oeh"] / f"python/{name}") for name in ("oeh-plugins", "oeh-eval",
                                                                                          "oeh-policy", "oeh-sdk")))
            self.assertEqual(self.preflight(Path(case["config"])), {DIRECT: [], REVIEW: []}, case["case_id"])
            self.assertEqual(scan([Path(case["config"]), Path(case["policy_configs"]["oeh_review"]["path"])]), [])
        self.assertEqual(rates, {"PnP": 30.0, "TableTop": 60.0, "LongHorizon": 30.0})
        verify_lock(self.tmp / "out/matrix.lock.json")

    def test_the_chunk_is_derived_from_the_pods_checkpoint_and_deploy_configs(self):
        for label, text, error in (
                ("frames-17", "dataloader:\n  num_frames: 17\n", "review: the template's max_chunk_steps 32 is not "
                                                                  "the 16 rows one OpenWAM generation gives"),
                ("no-dataloader", f"model: {CHECKPOINT}\n", "OpenWAM's chunk length is unknown")):
            with self.subTest(label):
                self.checkpoint_config(text)
                with self.assertRaisesRegex(CompileError, error):
                    self.compile(label, cases=CASES[:1])
        self.checkpoint_config(CHECKPOINT_CONFIG)
        config = self.pod["campaign"] / "checkpoints" / CHECKPOINT / "config.yaml"
        config.write_text(CHECKPOINT_CONFIG.replace("33", "34"))  # not the config.yaml the download lists
        with self.assertRaisesRegex(CompileError, "is not the config.yaml the observed checkpoint download lists"):
            self.compile("edited", cases=CASES[:1])

    def test_the_teacher_calls_stay_within_the_bridges_request_timeout(self):
        for label, edit, error in (
                ("first-call", lambda data: data["review"].update(first_call_extra_seconds=211),
                 r"call_seconds \+ first_call_extra_seconds = 301 s exceeds the released EBench bridge's "
                 r"request_timeout 300"),
                ("decision", lambda data: data["defaults"].update(decision_seconds=301),
                 "decision_seconds 301 exceeds the bridge's request_timeout 300")):
            with self.subTest(label), self.assertRaisesRegex(CompileError, error):
                self.compile(label, spec=self.spec(label, edit), cases=CASES[:1])

    def test_a_case_the_pinned_checkout_does_not_hold_as_the_panel_says_is_refused(self):
        genmanip = self.pod["campaign"] / "GenManip"
        case = panel_cases()[CASES[0]]
        task = genmanip / "configs/tasks" / f"{case['config_path']}.yml"
        layout = genmanip / "saved/tasks" / case["task_name"] / case["genmanip_seed"] / "meta_info.pkl"
        text, data = task.read_text(), layout.read_bytes()
        task.write_text(text.replace(f"num_steps: {case['native_step_limit']}", "num_steps: 999"))
        with self.assertRaisesRegex(CompileError, f"the panel's native_step_limit {case['native_step_limit']} differs "
                                                  "from the pinned step limit"):
            self.compile("steps", cases=CASES[:1])
        task.write_text(text)
        layout.unlink()
        with self.assertRaisesRegex(CompileError, "the EBench assets .saved/tasks. hold no layout for this case"):
            self.compile("layout", cases=CASES[:1])
        layout.write_bytes(data)
        fingerprint = self.pod["campaign"] / "ebench-asset-fingerprint.json"
        fingerprint.write_text(json.dumps(json.loads(fingerprint.read_text())[:1]))  # saved/assets only
        with self.assertRaisesRegex(CompileError, "fingerprints no .*saved/tasks"):
            self.compile("assets", cases=CASES[:1])
        write(genmanip / "configs/tasks/ebench/extra.yml", "evaluation_configs: []\n")
        git_commit(genmanip)  # a GenManip checkout off the pin
        with self.assertRaisesRegex(CompileError, "genmanip checkout .*GenManip is at [0-9a-f]{40}, pinned"):
            self.compile("head", cases=CASES[:1])

    def test_the_spec_check_refuses_other_roles_robodojo_only_review_settings_and_a_missing_template(self):
        guard = yaml.safe_load((PACKAGE / "examples/matrix/robodojo-review-panel60-guard.yaml").read_text())
        for label, edit, error in (
                ("guard", lambda data: data["review"].update(guard=guard["review"]["guard"]),
                 "benchmarks.ebench: review.guard is calibrated on RoboDojo and not ported to ebench"),
                ("brain", lambda data: data["review"]["teacher"].update(channel="brain"),
                 "review.teacher.channel brain runs on RoboDojo only"),
                ("template", lambda data: data["benchmarks"]["ebench"].update(templates={}),
                 "benchmarks.ebench.templates names no review template for the oeh_review condition"),
                ("hybrid", lambda data: data["conditions"].append(
                    {"id": "openwam_oeh_hybrid", "role": "oeh_hybrid", "display_name": "hybrid"}),
                 r"benchmarks.ebench: EBench runs \['direct', 'oeh_review'\] only")):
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
        with patch.object(ebench_adapter, "reviewable", lambda: ("robodojo",)):
            self.assertIn("EBench runs OEH's review condition only (mode review)", issues())
        other = dataclasses.replace(review, model={**review.model, "teacher_model_id": "another-model"})
        self.assertTrue(any("teacher_model_id 'another-model' must name the frozen review teacher's model"
                            in item for item in issues(other)))
        bare = dataclasses.replace(review, model={k: v for k, v in review.model.items() if k != "teacher_inputs"})
        self.assertIn("model identity missing teacher_inputs", issues(bare))
        self.accounts.unlink()
        self.assertTrue(any("credential file" in item and "does not exist" in item for item in issues()))


    def test_g6_the_campaign_compiles_and_loads_through_the_bench_row_and_the_model_reads_the_same_bytes(self):
        """G6 for the bench row bench.ebench (B7): the committed campaign compiles through the row (its Provider's
        spec_check once at load, a no-op as the compiler ran none for EBench there; emit once per case; freeze once per
        review case; no compiler-table entry and no compiler code left), `matrix run`'s load reaches the adapter through
        the row's own switch (the only active row), and what the Model reads is pinned: the frozen review block, the
        32-row chunk, the teacher inputs, and the teacher files by content. EBench's own check of the block still runs
        per case, at the top of emit, so a spec it refuses loads and fails to compile, as before the move. Byte equality
        with the compiler before the move is G1-bench's (scripts/plugin-gates/g1_bench.py)."""
        import collections
        from oeh_eval import ebench_provider, matrix_emit, plugins
        calls = collections.defaultdict(list)
        emit, freeze, spec_check, enabled = (ebench_provider.emit, ebench_provider.freeze, ebench_provider.spec_check,
                                             ebench_provider.enabled)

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
            self.assertNotIn("ebench", table)
        self.assertFalse(hasattr(matrix_emit, "emit_ebench"))
        with patch.object(ebench_provider, "spec_check", spy_spec_check), \
                patch.object(ebench_provider, "emit", spy_emit), patch.object(ebench_provider, "freeze", spy_freeze):
            lock = self.compile("g6")
            load_spec(self.tmp / "spec.yaml", self.pod["roots"])  # a load alone runs the check too, before any case
        self.assertEqual(calls["spec_check"], [(["direct", "oeh_review"], "ebench")] * 2)
        self.assertEqual(sorted(calls["emit"]), sorted(("ebench", case_id) for case_id in CASES))
        self.assertEqual(sorted(calls["freeze"]), sorted(CASES))
        panel = panel_cases()
        notes = json.loads(NOTES.read_text(encoding="utf-8"))["notes"]
        for case in lock["cases"]:
            entry, path = panel[case["case_id"]], Path(case["config"])
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIs(plugins.HOST.service(data, "bench.adapter"), ebench_provider)
            self.assertEqual([row.id for row in plugins.HOST.plugins() if plugins.HOST.active(data, row.id)],
                             ["bench.ebench"])
            with patch.object(ebench_provider, "enabled", spy_enabled), applied(launch_environment(path)):
                config = load_config(path)
            self.assertEqual(calls["enabled"][-1], ("ebench", case["case_id"]))
            self.assertIs(type(config), plugins.adapter("ebench"))
            self.assertEqual(data["conditions"][REVIEW]["model"]["teacher_inputs"], [
                "cam_overlook", "cam_left_wrist", "cam_right_wrist", "ee_state", "gripper_command_ledger",
                "gripper_measured_opening", "base_pose", "episode_start_ee_state", "task_instruction", "task_context",
                "native_step", "openwam_candidate", "previous_decision_record"])
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["conditions"][REVIEW]["configuration"]["configuration_ref"],
                             case["policy_configs"]["oeh_review"]["sha256"])
            self.assertEqual(frozen["review"], {
                "call_seconds": 90, "control_hz": 1.0 / entry["physics_dt"], "empty_candidate_holds": 3,
                "first_call_extra_seconds": 210, "hold_reserve_s": 12, "limits": {
                    "correction_max_rotation_rad": 0.35, "correction_max_steps": 5,
                    "correction_max_translation_m": 0.05, "home_max_steps": 32, "home_open_threshold": 0.8,
                    "row_max_rotation_rad": 0.1, "row_max_translation_m": 0.02, "student_max_steps": 32},
                "max_decisions": 0, "task": entry["family"],
                "task_source": f"task panel case {case['case_id']} (its task family, the prompt set's key)",
                "teacher": {"api": "codex_app_server", "base_url": "https://api.openai.com/v1",
                            "codex_accounts_file": str(self.accounts), "codex_program": "codex",
                            "context_images": 6, "image_max_edge": 480, "max_attempts": 4, "max_invalid": 6,
                            "max_output_tokens": None, "model": "gpt-6-astra", "prices_usd_per_million": None,
                            "prune_above_tokens": 180000, "reasoning_effort": "xhigh", "request_timeout_s": 150,
                            "retry_delays_s": [5, 15, 30]},
                "teacher_max_wait_s": 900, "turn_seconds": 1800})
            self.assertIn(entry["family"], notes)  # the teacher's note for the case's task family exists
            keys = ("schema", "mode", "benchmark", "max_chunk_steps", "embodiment")
            self.assertEqual({key: frozen[key] for key in keys},
                             {"schema": "oeh.policy.v1", "mode": "review", "benchmark": "ebench",
                              "max_chunk_steps": 32, "embodiment": "dual_arm_mobile_ee"})
            teacher = {name: digest for name, digest in frozen["identity_files"].items() if "/oeh_policy/teacher/" in name}
            self.assertEqual(sorted(Path(name).relative_to(Path(name).parents[1]).as_posix() for name in teacher),
                             ["ebench/SKILL.md", "ebench/task_context.json", "ebench/teacher_context.md",
                              "teacher/gate_prompt.md"])
            for name, digest in teacher.items():  # the files the Model is shown are the tree's, byte for byte
                self.assertEqual(sha_file(Path(name)), digest, name)
            self.assertEqual(self.preflight(path), {DIRECT: [], REVIEW: []}, case["case_id"])
        verify_lock(self.tmp / "g6/matrix.lock.json")
        # The block's keys are the row's: the control rate is per case, so a block value is an unknown key at load.
        spec = self.spec("rate", lambda data: data["benchmarks"]["ebench"].update(control_hz=30.0))
        with self.assertRaisesRegex(CompileError, r"benchmarks.ebench: unknown keys \['control_hz'\]"):
            load_spec(spec, self.pod["roots"])
        # EBench's own check still runs per case, in emit: the spec loads, its compile is refused.
        spec = self.spec("template", lambda data: data["benchmarks"]["ebench"].update(templates={}))
        load_spec(spec, self.pod["roots"])
        with self.assertRaisesRegex(CompileError, "benchmarks.ebench.templates names no review template for the "
                                                  "oeh_review condition"):
            self.compile("template", spec=spec, cases=CASES[:1])

class SpecTest(unittest.TestCase):
    def test_the_review_block_and_settings_are_the_robotwin_review_studys(self):
        spec, robotwin = load_spec(SPEC), load_spec(ROBOTWIN_SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [(DIRECT, "direct"), (REVIEW, "oeh_review")])
        self.assertEqual(spec["review"], robotwin["review"])  # teacher, effort, logins file and every timing
        for key in ("brain", "escalation"):
            self.assertEqual(spec[key], robotwin[key], key)
        self.assertEqual({key: spec["defaults"][key] for key in ("wall_seconds", "decision_seconds", "compute")},
                         {key: robotwin["defaults"][key] for key in ("wall_seconds", "decision_seconds", "compute")})
        # The first call: what the released EBench bridge gives one OpenWAM request (the vendored pinned file).
        timeout = yaml.safe_load((efx.FIXTURES / "OpenWAM/benchmarks/ebench/policy_config.yml").read_text())
        self.assertEqual(spec["review"]["call_seconds"] + spec["review"]["first_call_extra_seconds"],
                         timeout["request_timeout"])
        [comparison] = spec["comparisons"]
        self.assertEqual((comparison["match_on"], "inputs.action_fields" in comparison["require_equal"]),
                         (["seed", "actual_layout"], True))
        self.assertEqual(list(spec["benchmarks"]), ["ebench"])
        block = spec["benchmarks"]["ebench"]
        self.assertEqual(block["pins"], PINS)
        pinned = dict(re.findall(r"^(PIN_[A-Z_]+)=(\S*)", PINS_ENV.read_text(encoding="utf-8"), re.M))
        self.assertEqual(PINS, {key: pinned[name] for key, name in (
            ("genmanip", "PIN_GENMANIP"), ("ebench", "PIN_EBENCH"), ("genmanip_client", "PIN_GENMANIP_CLIENT"),
            ("xpolicylab", "PIN_XPL"))})
        self.assertEqual((block["checkpoint"]["name"], list(block["templates"]), block["embodiment"]),
                         (CHECKPOINT, ["review"], "dual_arm_mobile_ee"))
        self.assertEqual(block["root"], "/workspace/oeh-campaign/GenManip")
        self.assertEqual(scan([SPEC]), [])

    def test_the_template_carries_the_spec_teacher_so_a_hand_run_matches_the_study(self):
        spec = load_spec(SPEC)
        template = json.loads((REPO / TEMPLATE).read_text(encoding="utf-8"))
        self.assertEqual({key: value for key, value in template["review"].items() if key not in ("task", "control_hz")},
                         spec["review"])
        self.assertEqual((template["review"]["control_hz"], template["max_chunk_steps"]), (30.0, 32))
        self.assertTrue(template["model_id"].startswith(f"OpenWAM/{CHECKPOINT}@"))

    def test_both_study_cards_check_offline(self):
        for split, (count, tasks, path) in {"dev": (12, 12, DEV), "formal": (61, 26, FORMAL)}.items():
            planned = plan(load_card(CARDS[split]), roots={"oeh": str(REPO)})
            self.assertEqual(planned["errors"], [], split)
            self.assertEqual(planned["cases"], listed(path))
            self.assertEqual((len(planned["cases"]), len(planned["tasks"])), (count, tasks))
            self.assertEqual(planned["arms"], [DIRECT, REVIEW])
            card = planned["card"]
            self.assertEqual(card["study"]["split"], "development" if split == "dev" else "test")
            self.assertEqual(card["expect"], {"model": {"id": CHECKPOINT},
                                              "compute": {"gpu_model": "NVIDIA L40S", "driver_version": "580.159.04"}})
            self.assertEqual(card["budget"]["usd_per_gpu_hour"], 1.09)
            [power] = planned["power"]
            self.assertEqual((power["goal"], power["effect_pp"], power["assumed_loss_pp"], power["pairs_needed"]),
                             ("superiority", 20, 5, 61))
            estimate = planned["estimate"]
            self.assertLessEqual(estimate["usd"], card["budget"]["max_usd"])
            self.assertLessEqual(estimate["wall_hours"], card["budget"]["max_runner_hours"])
            if split == "formal":  # the formal size is the one that reaches the power the card asks for
                self.assertGreaterEqual(power["power"], 0.8)
                self.assertFalse([item for item in planned["warnings"] if "pairs give power" in item])
            else:
                self.assertLess(power["power"], 0.8)

    def test_the_determinism_note_says_what_pairs_match_on(self):
        note = DETERMINISM["ebench"]
        for text in ("Isaac Sim 4.1", "meta_info.pkl", "actual_layout", "Not yet observed"):
            self.assertIn(text, note)


class CommittedPanelTest(unittest.TestCase):
    """The committed panel and lists: 61 formal instances of all 26 families and 12 development instances, disjoint."""

    def setUp(self):
        self.panel = json.loads(PANEL.read_text(encoding="utf-8"))
        self.entry = self.panel["benchmarks"]["ebench"]
        self.formal = [case for case in self.entry["cases"] if case["role"] == "formal"]
        self.dev = [case for case in self.entry["cases"] if case["role"] == "dev"]

    def count(self, cases, key) -> dict:
        found: dict = {}
        for case in cases:
            found[case[key]] = found.get(case[key], 0) + 1
        return found

    def test_the_lists_are_the_panels_roles_and_name_its_hash(self):
        digest = hashlib.sha256(PANEL.read_bytes()).hexdigest()
        for path, cases in ((FORMAL, self.formal), (DEV, self.dev)):
            self.assertEqual(listed(path), [case["case_id"] for case in cases])
            self.assertIn(f"sha256 {digest}", path.read_text(encoding="utf-8"))
        self.assertEqual((list(self.panel["benchmarks"]), self.entry["status"]), (["ebench"], "frozen"))
        self.assertEqual((len(self.formal), len(self.dev)), (61, 12))

    def test_every_family_scored_stratified_by_category_and_the_development_cases_apart(self):
        data = listing()
        files = {item["config_path"]: item for item in data["task_files"]}
        families = {item["family"] for item in data["task_files"]}
        for case in self.entry["cases"]:
            item = files[case["config_path"]]
            self.assertEqual({key: case[key] for key in ("task_name", "category", "split", "track", "family",
                                                          "physics_dt")},
                             {key: item[key] for key in ("task_name", "category", "split", "track", "family",
                                                          "physics_dt")})
            self.assertEqual((case["domain"], case["native_step_limit"], case["seed"]),
                             (case["family"], item["num_steps"], int(case["genmanip_seed"])))
            self.assertLess(case["seed"], item["num_test"])
            self.assertEqual(case["case_id"], f"{case['family']}__{case['split']}__{case['genmanip_seed']}")
        self.assertEqual({case["family"] for case in self.formal}, families)
        self.assertEqual(sorted(json.loads(NOTES.read_text(encoding="utf-8"))["notes"]), sorted(families))
        self.assertEqual(self.count(self.formal, "category"), {"TableTop": 17, "PnP": 24, "LongHorizon": 20})
        self.assertEqual(self.count(self.dev, "category"), {"TableTop": 3, "PnP": 5, "LongHorizon": 4})
        self.assertEqual(self.count(self.dev, "split"), {"val_train": 12})
        self.assertEqual(len({case["family"] for case in self.dev}), 12)
        self.assertEqual(self.count(self.formal, "family"), self.entry["selection"]["formal_per_family"])
        self.assertEqual(set(self.count(self.formal, "family").values()), {2, 3})
        self.assertFalse({case["case_id"] for case in self.formal} & {case["case_id"] for case in self.dev})
        self.assertEqual(self.entry["selection"]["sources"], {LISTING.relative_to(REPO).as_posix(): sha_file(LISTING)})

    def test_the_script_reproduces_the_committed_files_from_the_committed_listing(self):
        def select(source: Path, out: Path) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, "-B", str(SCRIPT), "--listing", str(source), "--out", str(out)],
                                  capture_output=True, text=True, check=False)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = select(LISTING, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in (PANEL, FORMAL, DEV):
                relative = path.relative_to(REPO)
                self.assertEqual((out / relative).read_bytes(), path.read_bytes(), relative)
            # Any other listing is refused: the frozen panel or nothing.
            changed = LISTING.read_text().replace('"num_steps": 5000', '"num_steps": 4000', 1)
            other = write(out / "listing.json", changed)
            result = select(other, out / "other")
            self.assertEqual(result.returncode, 1)
            self.assertIn("is not the committed listing at the pin", result.stderr)
            self.assertFalse((out / "other").exists())


if __name__ == "__main__":
    unittest.main()
