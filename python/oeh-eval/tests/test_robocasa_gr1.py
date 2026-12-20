"""RoboCasa GR1 campaigns through OpenWAM's pinned `benchmarks/robocasa_gr1/single_eval.py` loop, end to end with
fakes.

Each attempt runs for real: `oeh_eval.robocasa_gr1_launch` starts the fake OpenWAM server and the RoboCasa GR1 client
as subprocesses; the client runs the vendored pinned `single_eval.py` with the vendored released client, which talks
to the server over a real WebSocket through the vendored OpenWAM client utilities, and the review condition runs the
OEH runtime and the real kernel in that process. Only the simulator (gymnasium and robocasa), the GR1 kinematics, the
model and the envs are fakes (see robocasa_gr1_fixture.py). No fixture result is a benchmark result.
"""

import ast
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import pytest

from oeh_eval import campaign as campaign_module
from oeh_eval import robocasa_gr1, robocasa_gr1_client, robocasa_gr1_launch, runtime_config
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.registry import load_config
from oeh_eval.robocasa_gr1_client import NATIVE_SCHEMA

import robocasa_gr1_fixture as fx
from test_shared_serving import L40S, ServiceHost

KERNEL = os.environ.get("OEH_TEST_KERNEL", str(fx.REPOSITORY / "target/debug/oeh"))
HAS_OEH_POLICY = importlib.util.find_spec("oeh_policy") is not None
# What the vendored released client, its utilities and the fakes import; oeh-eval itself needs none of it.
MISSING = [name for name in ("numpy", "yaml", "websockets", "PIL") if importlib.util.find_spec(name) is None]
needs_client_deps = unittest.skipIf(MISSING, f"RoboCasa GR1 client dependencies missing: {MISSING}")
MATCH = ["seed", "actual_layout", "initial_observation_sha256"]
REQUIRE = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_name",
           "policy.checkpoint_dir", "model.checkpoint_sha256", "model.normalization_sha256",
           "inputs.permitted_observations", "inputs.action_fields", "inputs.action_limits", "budgets", "compute"]
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
PAIR = [{"id": "direct_vs_oeh_review", "left": DIRECT, "right": REVIEW, "match_on": MATCH, "require_equal": REQUIRE}]
# EEF33 [l_xyz, l_rot6d, l_hand6, r_xyz, r_rot6d, r_hand6, waist3]
ARMS = [*range(0, 9), *range(15, 24)]
CARRIED = [*range(9, 15), *range(24, 30), 30, 31, 32]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def payloads(events: list[dict], kind: str) -> list[dict]:
    return [event["payload"] for event in events if event["kind"] == kind]


def load_source(path: Path, name: str):
    """A module from a vendored file, without writing bytecode beside it."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
        del sys.modules[name]
    return module


def load_text(text: str, name: str):
    module = types.ModuleType(name)
    sys.modules[name] = module
    try:
        exec(compile(text, f"<{name}>", "exec"), module.__dict__)
    finally:
        del sys.modules[name]
    return module


def review_helpers():
    """The oeh-policy tests' Responses API teacher fake and its assessment helper."""
    tests = str(fx.REPOSITORY / "python/oeh-policy/tests")
    if tests not in sys.path:
        sys.path.append(tests)
    try:
        from test_review_mode import KEY, FakeTeacher, assessment
    except ImportError as exc:
        raise unittest.SkipTest(f"the oeh-policy test helpers are not importable: {exc}")
    return KEY, FakeTeacher, assessment


def gr1_fields(packet: dict, left_dx: float = 0.0) -> dict:
    """A decision's edit and target for arms without a gripper (the GR1 tool has no gripper field)."""
    edit = {arm: {"delta_position": [left_dx if arm == "left" else 0.0, 0.0, 0.0],
                  "delta_rotation_vector": [0.0, 0.0, 0.0]} for arm in ("left", "right")}
    target = {arm: {"position": packet["current_eef"][arm]["position"],
                    "quaternion_wxyz": packet["current_eef"][arm]["quaternion_wxyz"]} for arm in ("left", "right")}
    return {"edit": edit, "target": target}


class FixtureSourcesTest(unittest.TestCase):
    """The vendored upstream files are the pinned ones, byte for byte, and the fakes keep their interfaces."""

    def setUp(self):
        self.manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())

    def text(self, name: str) -> str:
        return (fx.FIXTURES / name).read_text()

    def test_vendored_sources_match_their_manifest_and_the_pins(self):
        for tree, entry in self.manifest.items():
            present = sorted(path.relative_to(fx.FIXTURES / tree).as_posix() for path in (fx.FIXTURES / tree).rglob("*")
                             if path.is_file() and "__pycache__" not in path.parts)
            self.assertEqual(present, sorted(entry["files"]), tree)  # nothing unlisted
            for name, digest in entry["files"].items():
                self.assertEqual(fx.sha(fx.FIXTURES / tree / name), digest, name)
        pins = dict(re.findall(r"(?m)^(PIN_\w+)=(\S*)", (fx.REPOSITORY / "python/oeh-eval/ops/pod/pins.env").read_text()))
        self.assertEqual(self.manifest["robocasa-gr1-tabletop-tasks"]["commit"], robocasa_gr1.PINNED_ROBOCASA_GR1_COMMIT)
        self.assertEqual(pins["PIN_ROBOCASA_GR1"], robocasa_gr1.PINNED_ROBOCASA_GR1_COMMIT)
        self.assertEqual(self.manifest["OpenWAM"]["commit"], pins["PIN_XPL"])
        # robosuite at the release the GR1 env installs (and robocasa's __init__ accepts).
        self.assertEqual(self.manifest["robosuite"]["tag"], "v1.5.1")
        self.assertIn('__version__ = "1.5.1"', self.text("robosuite/robosuite/__init__.py"))
        self.assertIn("robosuite==1.5.1\n", (fx.REPOSITORY / "python/oeh-eval/ops/envs/robocasa_gr1.txt").read_text())
        self.assertIn("mujoco==3.2.6\n", (fx.REPOSITORY / "python/oeh-eval/ops/envs/robocasa_gr1.txt").read_text())

    def test_vendored_sources_match_pinned_checkouts_when_available(self):
        roots = {"OpenWAM": os.environ.get("OEH_TEST_OPENWAM_ROOT"),
                 "robocasa-gr1-tabletop-tasks": os.environ.get("OEH_TEST_ROBOCASA_GR1_ROOT"),
                 "robosuite": os.environ.get("OEH_TEST_ROBOSUITE_ROOT")}
        if not any(roots.values()):
            self.skipTest("set OEH_TEST_OPENWAM_ROOT / OEH_TEST_ROBOCASA_GR1_ROOT / OEH_TEST_ROBOSUITE_ROOT for the "
                          "upstream byte comparison")
        for tree, root in roots.items():
            for name in self.manifest[tree]["files"] if root else ():
                self.assertEqual((Path(root) / name).read_bytes(), (fx.FIXTURES / tree / name).read_bytes(), name)

    def test_server_entry_matches_openwams_deploy_server(self):
        """oeh_eval.robocasa_gr1_server (libero_openwam) replaces the module-level build_server_from_config, parses
        the argv with the module's own `_build_argparser` and calls `main(argv)`; the fake matches the real one."""
        tree = ast.parse(self.text("OpenWAM/openwam/deploy/server.py"))
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([arg.arg for arg in functions["build_server_from_config"].args.args],
                         ["cfg", "ckpt_dir", "device", "ckpt_name"])
        self.assertEqual([arg.arg for arg in functions["main"].args.args], ["argv"])
        calls = [node for node in ast.walk(functions["main"]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "build_server_from_config"]
        self.assertEqual(len(calls), 1)  # a global-name call, so the module attribute swap takes effect
        # `bash scripts/deploy.sh <ckpt_dir>` (the released GR1 serving command) adds only --ckpt-dir.
        self.assertIn('exec python "$SCRIPT_DIR/deploy.py" "${ckpt_args[@]}" "$@"', self.text("OpenWAM/scripts/deploy.sh"))
        self.assertIn("bash scripts/deploy.sh", self.text("OpenWAM/benchmarks/robocasa_gr1/README.md"))

        def flags(source):
            build = next(node for node in ast.parse(source).body
                         if isinstance(node, ast.FunctionDef) and node.name == "_build_argparser")
            found = {}
            for node in ast.walk(build):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
                    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                    name = node.args[0].value
                    dest = keywords["dest"].value if "dest" in keywords else name.lstrip("-").replace("-", "_")
                    found[dest] = ast.literal_eval(keywords["default"]) if "default" in keywords else None
            return found

        real = flags(self.text("OpenWAM/openwam/deploy/server.py"))
        self.assertEqual(flags(fx.FAKE_SERVER), real)
        self.assertEqual(set(real) - runtime_config.SERVER_PATH_FLAGS, set(robocasa_gr1.SERVER_DEFAULTS))
        self.assertEqual(robocasa_gr1.deploy_device(self.text("OpenWAM/configs/deploy.yaml")), "cuda:0")
        # The chunking the fake reproduces: generate when the buffer is empty, one row per request, RESET empties it;
        # a chunk is num_frames - 1 rows, num_frames from the checkpoint's dataloader config (33 for GR1).
        executor = self.text("OpenWAM/openwam/deploy/executors/sync_executor.py")
        for line in ("if len(self._action_buffer) == 0:", "action = self._action_buffer.popleft()",
                     "self._action_buffer.clear()"):
            self.assertIn(line, executor)
        self.assertIn('OmegaConf.update(inf, "num_frames", OmegaConf.select(dl, "num_frames", default=33), merge=False)',
                      self.text("OpenWAM/openwam/deploy/server.py"))
        self.assertRegex(self.text("OpenWAM/configs/dataloader/robocasa_gr1.yaml"), r"(?m)^num_frames: 33$")

    def test_the_fake_kinematics_keeps_the_released_interface(self):
        import numpy as np
        real = load_source(fx.FIXTURES / "OpenWAM/openwam/dataloader/utils/gr1_kinematics.py", "pinned_gr1_kinematics")
        fake = load_text(fx.KINEMATICS, "fixture_gr1_kinematics")
        for name in ("EEF33_DIM", "EEF33_SLICES", "STATE_KEYS"):
            self.assertEqual(getattr(fake, name), getattr(real, name), name)
        self.assertEqual([field.name for field in dataclasses.fields(fake.IKSolution)],
                         [field.name for field in dataclasses.fields(real.IKSolution)])

        def parameters(function):
            return [(p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()]
        for name in ("observation_to_eef33", "eef33_to_action_dict"):
            self.assertEqual(parameters(getattr(fake.GR1Kinematics, name)), parameters(getattr(real.GR1Kinematics, name)))
        self.assertIsInstance(inspect.getattr_static(fake.GR1Kinematics, "from_env"), classmethod)
        rot6d = np.random.default_rng(3).normal(size=6)  # Gram-Schmidt as the released solver reads a target
        np.testing.assert_allclose(fake.rot6d_to_matrix(rot6d), real.rot6d_to_matrix(rot6d), atol=1e-6)
        self.assertEqual(set(re.findall(r'"(action\.\w+)": slice', fx.GYM_UTILS)), set(real.ACTION_KEYS))

    def test_pinned_loop_facts_the_adapter_relies_on(self):
        import yaml
        loop = self.text("OpenWAM/benchmarks/robocasa_gr1/single_eval.py")
        self.assertIn('obs, _info = env.reset(seed=int(cfg.get("seed", 0)) + episode)', loop)
        self.assertIn('success = bool(info.get("success", False) or reward > 0)', loop)
        self.assertIn('f"[RESULT] episode={episode} success={success} "', loop)
        self.assertIn('print(f"[RESULT] episode={episode} failed max_steps={max_steps}")', loop)
        self.assertIn('print(f"Success rate: {successes}/{num_episodes} => {rate * 100:.1f}%")', loop)
        self.assertIn("policy = OpenWAMRoboCasaGR1Policy(", loop)
        make = next(node for node in ast.parse(loop).body if isinstance(node, ast.FunctionDef) and node.name == "_make_env")
        self.assertNotIn("seed", ast.get_source_segment(loop, make))  # the scene rng is the client's to seed
        config = yaml.safe_load(self.text("OpenWAM/benchmarks/robocasa_gr1/policy_config.yml"))
        self.assertEqual({key: config[key] for key in ("policy_name", "max_steps", "seed", *robocasa_gr1.LOOP_PROTOCOL)},
                         {"policy_name": "openwam", "max_steps": 720, "seed": 0, **robocasa_gr1.LOOP_PROTOCOL})
        self.assertEqual(robocasa_gr1.client_settings(config)["state_dim"], 33)
        sh = self.text("OpenWAM/benchmarks/robocasa_gr1/single_eval.sh")
        for line in ('-e "s/^host:.*/host: \\"${host}\\"/"', '-e "s/^port:.*/port: ${port}/"',
                     '-e "s|^env_id:.*|env_id: \\"${env_id}\\"|"',
                     'export PYTHONPATH="${ROBOCASA_GR1_PATH}:${SCRIPT_DIR}:${PYTHONPATH:-}"'):
            self.assertIn(line, sh)
        groot = self.text("robocasa-gr1-tabletop-tasks/robocasa/utils/gym_utils/gymnasium_groot.py")
        self.assertIn('id_name = f"gr1_unified/{class_name}"', groot)
        self.assertIn("] = f\"unlocked_waist: {raw_obs['language']}\"", groot)
        basic = self.text("robocasa-gr1-tabletop-tasks/robocasa/utils/gym_utils/gymnasium_basic.py")
        for line in ("np.random.seed(seed)", 'info["success"] = reward > 0', "truncated = False", "ignore_done=True",
                     "seed=seed,"):
            self.assertIn(line, basic)
        self.assertIn("task_seed = hash(class_name) & (2**32 - 1)",
                      self.text("robocasa-gr1-tabletop-tasks/robocasa/environments/tabletop/tabletop_24dc.py"))
        tabletop = self.text("robocasa-gr1-tabletop-tasks/robocasa/environments/tabletop/tabletop.py").splitlines()
        self.assertEqual(tabletop[277].strip(), "control_freq=20,")  # tabletop.py:278, the review's control rate
        self.assertIn("self.rng = np.random.default_rng(seed)", self.text("robosuite/robosuite/environments/base.py"))
        readme = self.text("robocasa-gr1-tabletop-tasks/README.md")
        self.assertEqual(re.findall(rf"(?m)^gr1_unified/(\w+)_{fx.ROBOT}_Env\s*$", readme), list(robocasa_gr1.TASKS))


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base)
        self.patch = patch.object(robocasa_gr1, "PINNED_ROBOCASA_GR1_COMMIT", self.host.commit)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def config(self, name="campaign.json", conditions=None, **kwargs):
        return fx.campaign(self.host, conditions or {DIRECT: fx.condition(self.host, "openwam_direct")},
                           self.base / name, **kwargs)

    def plan(self, config, condition_id=DIRECT):
        return AttemptPlan(f"oeheval-{fx.TASK}-{fx.SEED}-{condition_id}", "development",
                           config.scenario(fx.SEED, condition_id), config.conditions[condition_id],
                           self.base / "attempt")

    def test_campaign_binds_exactly_one_frozen_panel_case(self):
        config = load_config(self.config())
        self.assertEqual((config.task, config.seeds, config.env_id), (fx.TASK, (fx.SEED,), fx.ENV_ID))
        other = "PnPCanToDrawerClose"
        for key, value, message in (("task", "PickCup", "one of the 24 tabletop tasks"),
                                    ("env_id", robocasa_gr1.env_id(other), "env_id must be"),
                                    ("native_step_limit", 400, "native_step_limit differs from the frozen panel case"),
                                    ("num_episodes", 2, r"one native episode per attempt \(num_episodes 1\)"),
                                    ("tracked_diff_sha256", "unknown", "tracked_diff_sha256"),
                                    ("client_prefix", "nice -n 5", "client_prefix"),
                                    ("seeds", [8], "seeds must be exactly the frozen panel case seed"),
                                    ("task_panel", None, "task panel")):
            with self.subTest(key=key):
                data = json.loads(self.config().read_text())
                if key == "seeds":
                    data["seeds"] = value
                elif key == "task_panel":
                    del data["task_panel"]
                else:
                    data["benchmark_settings"][key] = value
                (self.base / f"{key}.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.base / f"{key}.json")
        path = self.config("moved.json", settings={"task": fx.TASK, "env_id": fx.ENV_ID},
                           panel_edit=lambda case: case.update(task=other, env_id=robocasa_gr1.env_id(other)))
        with self.assertRaisesRegex(ValueError, "task differs from the frozen panel case"):
            load_config(path)

    def test_only_the_pinned_checkout_runs_as_frozen(self):
        path = self.config()
        self.patch.stop()
        with self.assertRaisesRegex(ValueError, "RoboCasa GR1 source must be the pin"):
            load_config(path)
        self.patch.start()
        basic = self.host.root / "robocasa/utils/gym_utils/gymnasium_basic.py"
        basic.write_text(basic.read_text() + "# locally patched\n")
        with self.assertRaisesRegex(ValueError, r"tracked files differ from the frozen tree \(tracked_diff_sha256\)"):
            load_config(path).freeze_shared()
        # A checkout the pod left with tracked edits runs as recorded: the frozen digest is of that diff.
        load_config(self.config("dirty.json")).freeze_shared()

    def test_the_loop_settings_come_from_the_pinned_policy_config(self):
        frozen = load_config(self.config()).freeze_shared()
        self.assertEqual(frozen["native_step_limit"], 720)
        config = self.host.client_dir / "policy_config.yml"
        original = config.read_text()
        for old, new, message in (("max_steps: 720", "max_steps: 64", "native step limit 720 differs from the pinned "
                                                                       "policy_config.yml max_steps 64"),
                                  ("num_episodes: 1", "num_episodes: 2", "the pinned policy_config.yml runs"),
                                  ("enable_render: true", "enable_render: false", "the pinned policy_config.yml runs"),
                                  ("state_dim: 33", "state_dim: 29", "must run the EEF33 client"),
                                  ("seed: 0", "# no seed line", "no single top-level seed line")):
            with self.subTest(new=new):
                config.write_text(original.replace(old, new))
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.config()).freeze_shared()
        config.write_text(original)

    def test_preflight_holds_every_condition_to_the_released_client(self):
        config = load_config(self.config())
        scenario, plan = config.make_scenario(), self.plan(config)
        self.assertEqual(scenario.preflight(plan), [])

        def issues(**changes):
            condition = fx.condition(self.host, "openwam_direct")
            for path, value in changes.items():
                section, key = path.split("__")
                condition[section][key] = value
            changed = load_config(self.config("changed.json", {DIRECT: condition}))
            return changed.make_scenario().preflight(self.plan(changed))
        self.assertEqual(issues(budgets__max_chunk_steps=32),
                         ["the official loop steps one env action per act: max_chunk_steps must be 1"])
        self.assertEqual(issues(inputs__action_fields=["left_xyz"]),
                         [f"action fields must be the EEF33 layout {list(robocasa_gr1.EEF33_FIELDS)}"])
        self.assertEqual(issues(inputs__permitted_observations=["vision", "state", "instruction", "native"]),
                         ["permitted observations must be exactly the released client's vision, state and instruction"])
        self.assertEqual(issues(model__gpt_model_id="any"),
                         ["RoboCasa GR1 runs no hybrid condition: model.gpt_model_id must be absent"])
        self.assertEqual(issues(model__teacher_model_id=fx.TEACHER),
                         [f"model identity missing {name}" for name in ("teacher_provider", "teacher_inputs",
                                                                         "usage_source")] +
                         ["only the review OEH condition has a teacher: model.teacher_model_id must be absent"])
        self.assertEqual(issues(policy__dir=str(self.host.openwam / "benchmarks/robotwin")),
                         ["policy.dir must be the pinned OpenWAM benchmarks/robocasa_gr1 directory"])
        (self.host.checkpoint / "checkpoint_step_10000.safetensors").write_bytes(b"another weight file")
        self.assertIn("checkpoint_dir must hold config.yaml, normalization_stats.npy and one "
                      "checkpoint_step_*.safetensors", scenario.preflight(plan))

    def test_frozen_oeh_config_must_name_this_campaign(self):
        host = self.host
        kernel, key = self.base / "oeh-kernel", self.base / "secrets/teacher.env"
        kernel.write_text("fixture kernel\n")
        policy_config = self.base / "oeh.json"
        native = {"root": str(host.root), "openwam_root": str(host.openwam),
                  "official_client_path": str(host.client_dir / "openwam2robocasa_gr1_interface.py"),
                  "official_runner_path": str(host.client_dir / "single_eval.py"),
                  "official_config_path": str(host.client_dir / "policy_config.yml"),
                  "checkpoint_file": str(host.weights), "normalization_file": str(host.normalizer),
                  "task": "PnPCanToDrawerClose", "env_id": fx.ENV_ID, "seed": fx.SEED,
                  "tracked_diff_sha256": fx.tracked_diff(host.root), "port": 8848}
        data = {"schema": "oeh.policy.v1", "benchmark": "robocasa_gr1", "mode": "review",
                "embodiment": "dual_arm_ee16", "native_step_limit": 720, "kernel": str(kernel),
                "output": str(self.base / "runtime"), "checkpoint_sha256": fx.sha(host.weights),
                "normalization_sha256": fx.sha(host.normalizer),
                "review": {"teacher": {"model": fx.TEACHER, "api_key_file": str(key)}},
                "identity_files": {}, "robocasa_gr1": native}
        policy_config.write_text(json.dumps(data))
        config = load_config(self.config("oeh-campaign.json", {"oeh": fx.condition(host, "oeh",
                                                                                   policy_config=policy_config)}))
        scenario, plan = config.make_scenario(), self.plan(config, "oeh")
        self.assertEqual(scenario.preflight(plan), [
            "OEH embodiment profile must be gr1_eef33 for RoboCasa GR1",
            f"the review teacher's credential file {str(key)!r} does not exist on this host",
            "OEH policy config robocasa_gr1.task differs from the campaign",
            "OEH policy config must not pin the per-attempt server host/port",
            "OEH policy config does not pin oeh_policy/robocasa_gr1_entry.py in identity_files"])
        key.parent.mkdir()
        key.write_text("OPENAI_API_KEY=fixture\n")
        data.update(embodiment={"profile": "gr1_eef33"},
                    identity_files={"/workspace/oeh/python/oeh-policy/oeh_policy/robocasa_gr1_entry.py": "0" * 64})
        native.update(task=fx.TASK)
        del native["port"]
        policy_config.write_text(json.dumps(data))
        self.assertEqual(scenario.preflight(plan), [])
        for change, issue in (
                ({"output": "runtime"}, "OEH policy config output must be an absolute path"),
                ({"mode": "fast"}, "RoboCasa GR1's OEH condition runs review mode (oeh_policy.robocasa_gr1_review)"),
                ({"native_step_limit": 64}, "OEH policy config step limit differs from the campaign"),
                ({"normalization_sha256": "0" * 64}, "OEH policy config normalizer differs from the condition"),
                ({"checkpoint_sha256": "0" * 64}, "OEH policy config checkpoint differs from the condition's weight set"),
                ({"kernel": str(self.base / "missing-kernel")}, "OEH kernel named by the policy config is missing"),
                ({"review": {"teacher": {"model": "another-teacher", "api_key_file": str(key)}}},
                 f"model.teacher_model_id {fx.TEACHER!r} must name the frozen review teacher's model "
                 "'another-teacher'"),
                ({"robocasa_gr1": {**native, "seed": 8}}, "OEH policy config robocasa_gr1.seed differs from the campaign"),
                ({"robocasa_gr1": {**native, "official_runner_path": str(host.client_dir / "smoke_robocasa_gr1.py")}},
                 "OEH policy config robocasa_gr1.official_runner_path differs from the campaign")):
            with self.subTest(change=sorted(change)):
                policy_config.write_text(json.dumps({**data, **change}))
                self.assertEqual(scenario.preflight(plan), [issue])
        policy_config.write_text(json.dumps(data))
        with patch.object(robocasa_gr1, "reviewable", lambda: ("robodojo",)):  # the registry gates the mode
            self.assertEqual(scenario.preflight(plan),
                             ["RoboCasa GR1's OEH condition runs review mode (oeh_policy.robocasa_gr1_review)"])
        # The OEH runtime directory named after an execution is a leftover that refuses that execution.
        run = plan.attempt_id + ".r0badc0de"
        self.assertEqual(scenario.run_leftovers(plan, run), [])
        leftover = self.base / "runtime" / scenario.runtime_key(plan, run)
        leftover.mkdir(parents=True)
        self.assertEqual(scenario.run_leftovers(plan, run), [leftover])


class JudgeTest(unittest.TestCase):
    """`run_eval`'s own reading of the episode decides; the runner log must agree with it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base)
        with patch.object(robocasa_gr1, "PINNED_ROBOCASA_GR1_COMMIT", self.host.commit):
            self.config = load_config(fx.campaign(self.host, {DIRECT: fx.condition(self.host, "openwam_direct")},
                                                  self.base / "campaign.json"))
        self.plan = AttemptPlan(f"oeheval-{fx.TASK}-{fx.SEED}-{DIRECT}", "development",
                                self.config.scenario(fx.SEED, DIRECT), self.config.conditions[DIRECT],
                                self.base / "attempt")
        self.plan.output.mkdir()
        self.config.runs[self.plan.attempt_id] = self.plan.attempt_id + ".r0123abcd"  # what launch() records

    def tearDown(self):
        self.temp.cleanup()

    def write(self, *, success=True, steps=6, log=None, **native):
        data = {"schema": NATIVE_SCHEMA, "env_id": fx.ENV_ID, "env_made": fx.ENV_ID, "seed": fx.SEED,
                "env_seed": fx.SEED, "reset_seeds": [fx.SEED], "num_episodes": 1, "max_steps": 720, "settle_steps": 0,
                "returned": 0, "policy_class": "OpenWAMRoboCasaGR1Policy", "policy_resets": 1, "act_calls": steps,
                "native_steps": steps, "success": success, "reward": float(success), "terminated": False,
                "truncated": False, "initial_scene_sha256": "5" * 64, "hash_randomization": 0,
                "cwd": str(self.host.openwam), **native}
        (self.plan.output / "native-episode.json").write_text(json.dumps(data))
        if log is None:
            log = (f"\x1b[0m[RESULT] episode=0 success=True step={steps} reward=1.0 terminated=False truncated=False\n"
                   if success else "[RESULT] episode=0 failed max_steps=720\n")
            log += f"Success rate: {int(success)}/1 => {100.0 * success:.1f}%\n"
        (self.plan.output / "runner.log").write_text("[robocasa-gr1] repo=/fixture\n" + log)
        return self.plan.output / "native-episode.json"

    def judge(self, result):
        return self.config.make_judge().read_native(self.plan, result)

    def test_success_is_the_step_that_ended_the_episode(self):
        outcome = self.judge(self.write())
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score, outcome.actual_layout), (True, 1.0, "5" * 64))
        self.assertEqual(outcome.evidence_path, self.plan.output / "native-episode.json")

    def test_failure_runs_to_the_step_limit(self):
        outcome = self.judge(self.write(success=False, steps=720))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score), (False, 0.0))
        # A terminated step that did not succeed ends the episode early, and run_eval prints both lines.
        log = ("[RESULT] episode=0 success=False step=12 reward=0.0 terminated=True truncated=False\n"
               "[RESULT] episode=0 failed max_steps=720\nSuccess rate: 0/1 => 0.0%\n")
        outcome = self.judge(self.write(success=False, steps=12, terminated=True, log=log))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertIs(outcome.success, False)

    def test_inconsistent_or_missing_evidence_is_unjudged(self):
        cases = {"env_seed is None": dict(env_seed=None),
                 "reset_seeds is [7, 7]": dict(reset_seeds=[7, 7]),
                 "policy_class is 'RoboCasaGR1Endpoint'": dict(policy_class="RoboCasaGR1Endpoint"),
                 "hash_randomization is 1": dict(hash_randomization=1),
                 "policy_resets is 2": dict(policy_resets=2),
                 "one policy call per step": dict(act_calls=5),
                 "within the limit 720": dict(steps=721),
                 "stopped after 5 steps without success": dict(success=False, steps=5,
                                                               log="Success rate: 0/1 => 0.0%\n"),
                 "must record success, terminated and truncated": dict(terminated=None),
                 "initial scene was not fingerprinted": dict(initial_scene_sha256=None),
                 "runner log [RESULT] lines": dict(log="Success rate: 1/1 => 100.0%\n"),
                 "disagree with success True": dict(log="[RESULT] episode=0 success=True step=6 reward=1.0 "
                                                        "terminated=False truncated=False\n[RESULT] episode=0 failed "
                                                        "max_steps=720\nSuccess rate: 1/1 => 100.0%\n"),
                 "success rate [('0', '1')] is not 1/1": dict(log="[RESULT] episode=0 success=True step=6 reward=1.0 "
                                                                  "terminated=False truncated=False\n"
                                                                  "Success rate: 0/1 => 0.0%\n")}
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                outcome = self.judge(self.write(**kwargs))
                self.assertFalse(outcome.valid)
                self.assertIn(reason, outcome.reason)
        (self.plan.output / "native-episode.json").unlink()
        self.assertIn("native-episode.json", self.judge(None).reason)

    def test_an_attempt_this_process_never_launched_is_unjudged(self):
        result = self.write()
        del self.config.runs[self.plan.attempt_id]
        outcome = self.judge(result)
        self.assertFalse(outcome.valid)
        self.assertIn(f"no execution of {self.plan.attempt_id} was launched", outcome.reason)


class LauncherTest(unittest.TestCase):
    def test_runtime_policy_config_is_single_eval_sh_sed_with_the_case_seed(self):
        import yaml
        template = (fx.FIXTURES / "OpenWAM/benchmarks/robocasa_gr1/policy_config.yml").read_text()
        text = robocasa_gr1_launch.runtime_policy_config(template, "127.0.0.1", 50123, fx.ENV_ID, fx.SEED)
        self.assertIn('host: "127.0.0.1"\n', text)
        self.assertIn("port: 50123\n", text)
        self.assertIn(f'env_id: "{fx.ENV_ID}"\n', text)
        changed = {"host": "127.0.0.1", "port": 50123, "env_id": fx.ENV_ID, "seed": fx.SEED}
        self.assertEqual(yaml.safe_load(text), yaml.safe_load(template) | changed)
        for env_id, seed, message in (("robocasa/PnPCupToDrawerClose", 7, "gr1_unified"), (fx.ENV_ID, -1, "seed"),
                                      (fx.ENV_ID, True, "seed")):
            with self.subTest(env_id=env_id, seed=seed), self.assertRaisesRegex(ValueError, message):
                robocasa_gr1_launch.runtime_policy_config(template, "127.0.0.1", 1, env_id, seed)
        with self.assertRaisesRegex(ValueError, "no single top-level seed line"):
            robocasa_gr1_launch.runtime_policy_config(template + "seed: 3\n", "127.0.0.1", 1, fx.ENV_ID, fx.SEED)

    def test_client_environment_mirrors_single_eval_sh(self):
        spec = {"client": {"pythonpath": ["/robocasa-gr1", "/OpenWAM/benchmarks/robocasa_gr1"],
                           "environment": {"PYTHONHASHSEED": "0", "MUJOCO_GL": "egl"},
                           "unset": ["OEH_POLICY_CONFIG", "OEH_CODEX_HOME"]}}
        env = robocasa_gr1_launch.client_environment(spec, {"PYTHONPATH": "/extra", "OEH_POLICY_CONFIG": "/x.json",
                                                            "OEH_CODEX_HOME": "/codex", "PATH": "/bin"})
        self.assertEqual(env, {"PATH": "/bin", "PYTHONHASHSEED": "0", "MUJOCO_GL": "egl",
                               "PYTHONPATH": "/robocasa-gr1:/OpenWAM/benchmarks/robocasa_gr1:/extra"})


@needs_client_deps
class RoboCasaGR1CampaignTest(unittest.TestCase):
    """Real launcher, server entry, client, pinned loop and released client; fake simulator, kinematics and model."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def host(self, **kwargs):
        host = fx.build(self.base / "host", **kwargs)
        patcher = patch.object(robocasa_gr1, "PINNED_ROBOCASA_GR1_COMMIT", host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)
        return host

    def run_campaign(self, host, conditions, name="out", **kwargs):
        path = fx.campaign(host, conditions, self.base / f"{name}.json", **kwargs)
        return run_campaign(load_config(path), self.base / name), self.base / name

    def attempt(self, root, row):
        return root / "attempts" / row["attempt_id"]

    def review(self, host, script, **kwargs):
        """A frozen review config whose teacher is the policy tests' fake Responses API answering `script`."""
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("the review condition needs oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        key_value, fake, _ = review_helpers()
        teacher = fake(script)
        self.addCleanup(teacher.close)
        key = self.base / "secrets/openai.env"
        key.parent.mkdir(exist_ok=True)
        key.write_text(f"OPENAI_API_KEY={key_value}\n")
        frozen = fx.oeh_config(host, self.base / "review.frozen.json", kernel=KERNEL,
                               teacher=fx.teacher_block(teacher.url, key), **kwargs)
        return frozen, teacher

    def test_direct_condition_runs_the_pinned_loop_and_is_judged_from_its_episode(self):
        host = self.host()
        report, root = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], True)
        attempt = self.attempt(root, row)
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual(row["native"]["actual_layout"], native["initial_scene_sha256"])
        self.assertEqual({key: native[key] for key in ("act_calls", "native_steps", "env_seed", "reset_seeds",
                                                       "policy_class", "hash_randomization", "unsolved_steps",
                                                       "ik_failures", "success", "terminated", "truncated")},
                         {"act_calls": 6, "native_steps": 6, "env_seed": fx.SEED, "reset_seeds": [fx.SEED],
                          "policy_class": "OpenWAMRoboCasaGR1Policy", "hash_randomization": 0, "unsolved_steps": 0,
                          "ik_failures": 0, "success": True, "terminated": False, "truncated": False})
        events = rows(attempt / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        for kind in ("observation", "action_proposed", "native_step_completed"):
            self.assertEqual(kinds.count(kind), 6, kind)
        self.assertNotIn("action_executed", kinds)  # no OEH receipt exists in condition 1
        self.assertEqual(payloads(events, "native_env_made"), [{"env_id": fx.ENV_ID, "seed": fx.SEED,
                                                                "enable_render": True,
                                                                "arguments": ["enable_render", "seed"]}])
        self.assertEqual([item["seed"] for item in payloads(events, "native_reset")], [fx.SEED])
        [layout] = payloads(events, "initial_layout")
        self.assertEqual((layout["scene_sha256"], layout["actual_seed"]), (native["initial_scene_sha256"], fx.SEED))
        observation = payloads(events, "observation")[0]
        self.assertEqual(observation["fields"], ["instruction", "state", "vision"])
        self.assertEqual(set(observation["descriptor"]["vision"]), {"ego_view"})
        self.assertEqual(observation["descriptor"]["state"]["eef33"]["shape"], [33])
        self.assertNotIn("policy_input_sha256", observation)
        self.assertNotIn("EVALUATOR_ONLY", (attempt / "evidence/policy_events").read_text())
        # Each step's env action is the released client's IK solve of exactly the recorded EEF33 row.
        steps = payloads(events, "native_step_completed")
        self.assertEqual([step["sha256"] for step in steps], [item["sha256"] for item in payloads(events, "action_proposed")])
        self.assertTrue(all(step["solved"] and step["solves"] == 1 and step["ik_converged"] for step in steps))
        self.assertTrue(all(len(item["action"]) == 33 for item in payloads(events, "action_proposed")))
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["entry"], env["differences"]), (runtime_config.ROBOCASA_GR1_CLIENT_ENTRY, []))
        effective = env["effective"]
        self.assertEqual({key: effective[key] for key in ("env_id", "seed", "env_seed", "max_steps", "robot",
                                                          "control_freq", "ignore_done", "hash_seed", "policy_factory",
                                                          "head_camera_key", "state_dim")},
                         {"env_id": fx.ENV_ID, "seed": fx.SEED, "env_seed": fx.SEED, "max_steps": 720,
                          "robot": fx.ROBOT, "control_freq": 20, "ignore_done": True, "hash_seed": "0",
                          "policy_factory": "openwam2robocasa_gr1_interface.OpenWAMRoboCasaGR1Policy",
                          "head_camera_key": "video.ego_view_pad_res256_freq20", "state_dim": 33})
        self.assertIn("openwam:openwam/dataloader/utils/gr1_kinematics.py", effective["files_sha256"])
        self.assertEqual(row["runtime_config"]["single_eval"]["env_seed"], fx.SEED)
        self.assertNotIn("policy_factory", row["runtime_config"]["single_eval"])
        server = json.loads((attempt / "evidence/runtime_config_policy").read_text())
        self.assertEqual((server["entry"], server["differences"]), ("openwam_server", []))
        built = server["constructor_args"]
        self.assertEqual((built["ckpt_name"], built["device"], built["server_args"]),
                         (fx.WEIGHTS, "cuda:0", robocasa_gr1.SERVER_DEFAULTS))  # deploy.sh's: no inference flag
        self.assertEqual(row["runtime_config"]["openwam"]["ckpt_dir"], str(host.checkpoint))
        spec = json.loads((attempt / "evidence/robocasa_gr1_launch").read_text())
        self.assertIn("OEH_CODEX_HOME", spec["server"]["unset"])
        self.assertIn("OEH_CODEX_HOME", spec["client"]["unset"])
        self.assertEqual(spec["client"]["environment"]["PYTHONHASHSEED"], "0")
        launcher = json.loads((attempt / "evidence/launcher_report").read_text())
        self.assertEqual((launcher["status"], launcher["client"]["returncode"]), (0, 0))
        self.assertEqual(launcher["server"]["pong"]["type"], "pong")
        runtime = (attempt / "evidence/runtime_policy_config").read_text()
        self.assertIn(f'env_id: "{fx.ENV_ID}"\n', runtime)
        self.assertIn(f"seed: {fx.SEED}\n", runtime)
        self.assertIn(f"port: {launcher['port']}\n", runtime)
        log = (attempt / "evidence/runner_log").read_text()
        self.assertIn("[RESULT] episode=0 success=True step=6 reward=1.0 terminated=False truncated=False", log)
        self.assertIn("Success rate: 1/1 => 100.0%", log)
        wire = [message["type"] for message in rows(attempt / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset"] + ["obs"] * 6)  # the launcher's ping, then the client's
        self.assertEqual(json.loads((attempt / "fake-server-env.json").read_text()),
                         {"OEH_CODEX_HOME": None, "OEH_POLICY_CONFIG": None})

    def test_direct_and_review_are_one_matched_pair_when_the_teacher_takes_openwams_chunks(self):
        """Two 4-row OpenWAM chunks, each reviewed and taken whole: the review condition executes exactly the rows the
        direct condition executes, and the pair matches with exact action parity."""
        host = self.host(success_after=8)
        _, _, assessment = review_helpers()

        def student(packet, body):
            return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "aligned",
                    **gr1_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}
        frozen, teacher = self.review(host, [student])
        report, root = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct"),
                                                REVIEW: fx.condition(host, "oeh", policy_config=frozen)},
                                         comparisons=PAIR)
        statuses = {row["condition"]: (row["status"], row["status_reason"], row["native"]["success"])
                    for row in report["attempts"]}
        self.assertEqual(statuses, {DIRECT: ("completed", None, True), REVIEW: ("completed", None, True)})
        pair = report["matched_comparisons"][str(fx.SEED)]["direct_vs_oeh_review"]
        self.assertEqual(pair["status"], "matched", pair)
        self.assertIs(pair["initial_observation_identical"], True)
        self.assertEqual((pair["action_parity_exact"], pair["action_counts"]), (True, [8, 8]))
        direct, oeh = (self.attempt(root, row) for row in sorted(report["attempts"], key=lambda r: r["condition"]))
        events = rows(oeh / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        for kind in ("oeh_admission", "oeh_receipt", "action_executed", "native_action_submitted",
                     "native_step_completed"):
            self.assertEqual(kinds.count(kind), 8, kind)
        self.assertEqual(len(teacher.requests), 2)
        observed = [item["policy_input_sha256"] for item in payloads(events, "observation")]
        self.assertEqual(observed, [item["sha256"] for item in payloads(events, "policy_input")])
        executed = [item["sha256"] for item in payloads(events, "action_executed")]
        self.assertEqual(executed, [item["sha256"] for item in payloads(events, "native_step_completed")])
        # Each decision read one fresh full chunk through the released client: RESET, then one request per row.
        wire = [message["type"] for message in rows(oeh / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset"] + (["reset"] + ["obs"] * 4) * 2)
        native = json.loads((oeh / "evidence/native_result").read_text())
        self.assertEqual((native["policy_class"], native["act_calls"], native["native_steps"]),
                         ("RoboCasaGR1Endpoint", 8, 8))
        env = json.loads((oeh / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["differences"], env["effective"]["policy_factory"]),
                         ([], "oeh_policy.robocasa_gr1_entry.make_policy"))
        seal = json.loads((oeh / "evidence/oeh_runtime_seal").read_text())
        self.assertIn("events.jsonl", seal["files"])
        # The teacher reads the arms' poses, each hand's closure and the waist; no gripper field anywhere.
        sent = json.dumps(teacher.requests)
        self.assertNotIn("gripper", json.dumps(teacher.requests[0]["tools"]))
        self.assertNotIn("EVALUATOR_ONLY", sent)
        self.assertIn("hand_closure_command", sent)
        self.assertIn("waist_deg", sent)
        released = json.loads((direct / "evidence/runtime_config_env").read_text())["effective"]["policy_factory"]
        self.assertEqual(released, "openwam2robocasa_gr1_interface.OpenWAMRoboCasaGR1Policy")
        self.assertNotIn("oeh_admission", [event["kind"] for event in rows(direct / "evidence/policy_events")])

    def test_a_teacher_correction_moves_the_arms_and_holds_the_hands_and_the_waist(self):
        """Decision 0 edits OpenWAM's chunk (+1 cm in x for the left hand, 3 rows): its rows hold both hands and the
        waist at their last commands. Decision 1 takes OpenWAM's next chunk whole: hands and waist follow it again."""
        import numpy as np
        host = self.host(success_after=7)
        _, _, assessment = review_helpers()

        def edit(packet, body):
            return {"request_id": packet["request_id"], "mode": "edit", "steps": 3, "reason": "reach further",
                    **gr1_fields(packet, left_dx=0.01), "assessment": assessment(intent="misaligned", first=True)}

        def student(packet, body):
            return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "aligned",
                    **gr1_fields(packet), "assessment": assessment()}
        frozen, teacher = self.review(host, [edit, student])
        report, root = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct"),
                                                REVIEW: fx.condition(host, "oeh", policy_config=frozen)},
                                         comparisons=PAIR)
        rows_by = {row["condition"]: row for row in report["attempts"]}
        self.assertEqual(rows_by[REVIEW]["status"], "completed", rows_by[REVIEW]["status_reason"])
        self.assertIs(rows_by[REVIEW]["native"]["success"], True)
        pair = report["matched_comparisons"][str(fx.SEED)]["direct_vs_oeh_review"]
        self.assertEqual((pair["status"], pair["action_parity_exact"], pair["action_parity_first_divergence"],
                          pair["action_counts"]), ("matched", False, 0, [7, 7]))
        events = rows(self.attempt(root, rows_by[REVIEW]) / "evidence/policy_events")
        executed = np.asarray([item["action"] for item in payloads(events, "action_executed")], dtype=np.float32)
        proposals = [np.asarray(item["actions"], dtype=np.float32) for item in payloads(events, "vla_full_proposal")]
        self.assertEqual((len(executed), len(proposals)), (7, 2))
        # Decision 0: the left hand moved past OpenWAM's rows; hands and waist held at the measured start (0 here),
        # where OpenWAM's rows closed the hands by 0.02 rad a row and turned the waist.
        self.assertTrue(np.all(executed[:3, 0] > proposals[0][:3, 0] + 0.001))
        np.testing.assert_allclose(executed[:3, 15:24], proposals[0][:3, 15:24], atol=1e-5)  # right arm: no offset
        np.testing.assert_array_equal(executed[:3][:, CARRIED], np.zeros((3, len(CARRIED)), np.float32))
        self.assertTrue(np.all(proposals[0][:3][:, CARRIED[:12]] > 0.019))
        # Decision 1: OpenWAM's own rows, hands and waist included, exactly as the server sent them.
        np.testing.assert_array_equal(executed[3:], proposals[1][:4])
        self.assertTrue(np.all(executed[3:][:, CARRIED[:12]] > 0.019))
        _, fake, _ = review_helpers()
        previous = fake.latest_packet(teacher.requests[1])["previous_result"]
        self.assertEqual((previous["mode"], previous["executed_steps"]), ("edit", 3))
        self.assertEqual(previous["executed_hand_closure"], [{"left": 0.0, "right": 0.0}] * 3)
        self.assertNotIn("executed_gripper_closed", previous)

    def test_failed_episode_runs_to_the_step_limit_and_is_judged_fail(self):
        host = self.host(success_after=None, max_steps=5)
        report, root = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct")},
                                         panel_edit=lambda case: case.update(native_step_limit=5))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], False)
        attempt = self.attempt(root, row)
        self.assertEqual(json.loads((attempt / "evidence/native_result").read_text())["native_steps"], 5)
        log = (attempt / "evidence/runner_log").read_text()
        self.assertIn("[RESULT] episode=0 failed max_steps=5", log)
        self.assertIn("Success rate: 0/1 => 0.0%", log)

    def test_runtime_config_mismatch_refuses_before_the_policy_runs(self):
        host = self.host()
        original = robocasa_gr1.RoboCasaGR1Scenario.expected_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "request_timeout": 299}

        with patch.object(robocasa_gr1.RoboCasaGR1Scenario, "expected_runtime", drifted):
            report, root = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("request_timeout: ran 300, frozen 299", row["status_reason"])
        events = rows(self.attempt(root, row) / "evidence/policy_events")
        self.assertNotIn("observation", [event["kind"] for event in events])

    def test_server_config_mismatch_refuses_before_loading_weights(self):
        host = self.host()
        original = robocasa_gr1.RoboCasaGR1Scenario.expected_policy_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "device": "cuda:1"}

        with patch.object(robocasa_gr1.RoboCasaGR1Scenario, "expected_policy_runtime", drifted):
            report, root = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("device: ran 'cuda:0', frozen 'cuda:1'", row["status_reason"])
        attempt = self.attempt(root, row)
        self.assertFalse((attempt / "fake-server-env.json").exists())  # refused before build_server_from_config ran
        self.assertIn("effective OpenWAM server config differs", (attempt / "evidence/policy_server_log").read_text())

    def test_a_pinned_file_edited_after_the_freeze_refuses_the_attempt(self):
        host = self.host()
        original = robocasa_gr1.RoboCasaGR1Scenario.launch

        def edit_then_launch(scenario, plan, run_id, sidecar):
            basic = host.root / "robocasa/utils/gym_utils/gymnasium_basic.py"
            basic.write_text(basic.read_text() + "# edited after the freeze\n")
            return original(scenario, plan, run_id, sidecar)

        with patch.object(robocasa_gr1.RoboCasaGR1Scenario, "launch", edit_then_launch):
            report, _ = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("files_sha256", row["status_reason"])

    def test_simulator_steps_the_evaluator_did_not_record_are_invalid_evidence(self):
        host = self.host()
        real = campaign_module._run_command

        def drop_a_step(command, *, cwd, env, timeout, log_path):
            result = real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            sidecar = Path(env["OEH_EVAL_EVENTS"])
            lines = sidecar.read_text().splitlines()
            last = max(i for i, line in enumerate(lines) if json.loads(line)["kind"] == "native_step_completed")
            sidecar.write_text("\n".join(lines[:last] + lines[last + 1:]) + "\n")
            return result

        with patch.object(campaign_module, "_run_command", side_effect=drop_a_step):
            report, _ = self.run_campaign(host, {DIRECT: fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertTrue(row["native"]["valid"])
        self.assertIn("simulator step records differ from the native step count", row["status_reason"])
        self.assertIn("simulator steps differ from the recorded action_proposed actions", row["status_reason"])

    @pytest.mark.slow  # waits out a 5 s wall clock
    def test_wall_clock_limit_stops_both_processes(self):
        host = self.host(success_after=None, step_seconds=0.05)  # 720 steps would take 36 s
        condition = fx.condition(host, "openwam_direct")
        condition["budgets"].update(wall_seconds=5, server_ready_seconds=4)
        report, root = self.run_campaign(host, {DIRECT: condition})
        row = report["attempts"][0]
        self.assertEqual((row["status"], row["status_reason"]), ("aborted", "wall-clock timeout"))
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertEqual(launcher["stopped"], "SIGTERM")
        for pid in (launcher["server"]["pid"], launcher["client"]["pid"]):
            with self.assertRaises(ProcessLookupError):  # nothing keeps a GPU after the attempt
                os.kill(pid, 0)

    def test_server_that_never_becomes_ready_aborts_the_attempt(self):
        host = self.host()
        condition = fx.condition(host, "openwam_direct")
        condition["budgets"]["server_ready_seconds"] = 3
        (host.openwam / "openwam/deploy/server.py").write_text(
            "import argparse\n\n\n"
            "def build_server_from_config(cfg, ckpt_dir, device='cuda', ckpt_name=None):\n"
            "    raise RuntimeError('fixture: no GPU')\n\n\n"
            "def _build_argparser():\n    parser = argparse.ArgumentParser()\n"
            "    for flag in ('--config', '--ckpt-dir', '--ckpt-name', '--host', '--port'):\n"
            "        parser.add_argument(flag)\n    parser.add_argument('overrides', nargs='*')\n    return parser\n\n\n"
            "def main(argv=None):\n    args = _build_argparser().parse_args(argv)\n"
            "    build_server_from_config({}, args.ckpt_dir, 'cuda:0', args.ckpt_name)\n")
        report, root = self.run_campaign(host, {DIRECT: condition})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "aborted")
        self.assertIn("runner exited 3", row["status_reason"])
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertIn("exited 1 before it was ready", launcher["server"]["failure"])
        self.assertIn("fixture: no GPU", (self.attempt(root, row) / "evidence/policy_server_log").read_text())



@needs_client_deps
class RoboCasaGR1SharedServingTest(ServiceHost, unittest.TestCase):
    """Attempts on a shared OpenWAM service (`compute.serving`): the real `oeh_eval.shared_openwam` process over the
    fixture's fake server, started with the command `oeh-eval serve-openwam` builds from the campaign config, on this
    host (one GPU's service) or in a pool (an inference pod's, found through the pool's directory; advertised here on
    loopback)."""

    def setUp(self):
        pytest.importorskip("websockets")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.host = fx.build(self.base / "host", success_after=8)
        patcher = patch.object(robocasa_gr1, "PINNED_ROBOCASA_GR1_COMMIT", self.host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.host_setup(self.base)

    def shared(self, condition: dict, pool: str | None) -> dict:
        layout = {"mode": "shared", "sessions_per_gpu": 2, "manifest_root": str(self.manifests)}
        if pool:
            layout["service_pool"] = pool
        condition["compute"].update(policy_gpu_model=L40S[0], env_gpu_model=L40S[0], driver_version=L40S[1],
                                    concurrency=2, serving=layout)
        return condition

    def run_shared(self, conditions: dict, pool: str | None, **kwargs):
        path = fx.campaign(self.host, conditions, self.base / "campaign.json", **kwargs)
        with patch("oeh_eval.serving.advertised_host", lambda: "127.0.0.1"):
            command = self.start_service(path)
        if pool:
            self.assertEqual(Path(command["manifest"]).parent, self.manifests / pool)
        return run_campaign(load_config(path), self.base / "out"), command

    def direct_on(self, pool: str | None) -> None:
        report, command = self.run_shared({DIRECT: self.shared(fx.condition(self.host, DIRECT), pool)}, pool)
        [row] = report["attempts"]
        attempt = self.base / "out/attempts" / row["attempt_id"]
        self.assertEqual(row["status"], "completed", (row["status_reason"], (attempt / "runner.log").read_text()[-3000:]))
        self.assertIs(row["native"]["success"], True)
        manifest = self.assert_sealed_session(attempt, row, command)
        launcher = json.loads((attempt / "launcher.json").read_text())
        self.assertNotIn("server", launcher)
        self.assertEqual(launcher["host"], "127.0.0.1")
        self.assertIn(launcher["port"], manifest["service"]["session_ports"])
        config = (attempt / robocasa_gr1.RUNTIME_POLICY_CONFIG).read_text()
        self.assertIn(f"port: {launcher['port']}", config)
        self.assertIn('host: "127.0.0.1"', config)

    def test_a_direct_attempt_leases_a_session_of_this_hosts_service_and_starts_no_server(self):
        self.direct_on(None)

    def test_a_direct_attempt_leases_a_session_of_a_pool_service(self):
        self.direct_on("infer-gr1")

    def test_direct_and_review_match_on_one_pool_service(self):
        """The exclusive matched pair (two whole 4-row chunks taken), each arm on its own session of one pooled
        service: the review arm executes exactly the direct arm's rows."""
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("the review condition needs oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        key_value, fake, assessment = review_helpers()

        def student(packet, body):
            return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "aligned",
                    **gr1_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}
        teacher = fake([student])
        self.addCleanup(teacher.close)
        key = self.base / "secrets/openai.env"
        key.parent.mkdir(exist_ok=True)
        key.write_text(f"OPENAI_API_KEY={key_value}\n")
        frozen = fx.oeh_config(self.host, self.base / "review.frozen.json", kernel=KERNEL,
                               teacher=fx.teacher_block(teacher.url, key))
        conditions = {DIRECT: self.shared(fx.condition(self.host, DIRECT), "infer-gr1"),
                      REVIEW: self.shared(fx.condition(self.host, "oeh", policy_config=frozen), "infer-gr1")}
        report, command = self.run_shared(conditions, "infer-gr1", comparisons=PAIR)
        for row in report["attempts"]:
            attempt = self.base / "out/attempts" / row["attempt_id"]
            self.assertEqual((row["status"], row["native"]["success"]), ("completed", True), row["status_reason"])
            self.assert_sealed_session(attempt, row, command)
        pair = report["matched_comparisons"][str(fx.SEED)]["direct_vs_oeh_review"]
        self.assertEqual(pair["status"], "matched", pair)
        self.assertEqual((pair["action_parity_exact"], pair["action_counts"]), (True, [8, 8]))
        self.assertEqual(len(teacher.requests), 2)
