"""RoboCasa365 campaigns through OpenWAM's pinned `benchmarks/robocasa365/single_eval.py` loop, end to end with fakes.

Each attempt runs for real: `oeh_eval.robocasa365_launch` starts the fake OpenWAM server and the RoboCasa365 client as
subprocesses; the client runs the vendored pinned loop's own `main(argv)`, which drives robocasa's vendored gym wrapper
and dataset registry and talks to the server with the vendored released client over a real WebSocket. Only the kitchen
(a kinematic PandaOmron), the gymnasium/robocasa/robosuite import surface, the model, the teacher and the conda envs are
fakes (see robocasa365_fixture.py); the review condition runs OEH's real kernel. No fixture result is a benchmark
result.
"""

import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pytest
import yaml

from oeh_eval import campaign as campaign_module
from oeh_eval import robocasa365, robocasa365_client, robocasa365_evidence, robocasa365_launch, runtime_config
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.record import plain
from oeh_eval.registry import load_config
from oeh_eval.report import _field as report_field
from oeh_eval.robocasa365_client import NATIVE_SCHEMA

import robocasa365_fixture as fx
from test_shared_serving import L40S, ServiceHost

KERNEL = os.environ.get("OEH_TEST_KERNEL", str(fx.REPOSITORY / "target/debug/oeh"))
needs_kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")
MATCH = ["seed", "actual_layout", "initial_observation_sha256"]
REQUIRE = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_dir",
           "model.checkpoint_sha256", "model.normalization_sha256", "inputs", "budgets", "compute"]
PAIR = [{"id": "direct_vs_oeh_review", "left": "openwam_direct", "right": "openwam_oeh_review", "match_on": MATCH,
         "require_equal": REQUIRE}]
CAMERAS = {"robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"}
STATE = {"base_position", "base_rotation", "end_effector_position_relative", "end_effector_rotation_relative",
         "gripper_qpos"}
POLICY_CONFIG = fx.FIXTURES / "OpenWAM/benchmarks/robocasa365/policy_config.yml"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def pins() -> dict[str, str]:
    text = (fx.REPOSITORY / "python/oeh-eval/ops/pod/pins.env").read_text()
    return dict(re.findall(r"(?m)^(PIN_[A-Z0-9_]+)=([0-9a-f]*)", text))


def scene(seed: int) -> str:
    layout, style = fx.expected_scene(seed)
    return f"seed={seed} layout={layout} style={style}"


class PinnedHost:
    """A fixture host whose checkouts the adapter takes for the pins (the fixture commits are not the upstream ones)."""

    def pinned_host(self, base: Path, **kwargs) -> fx.Host:
        host = fx.build(base, **kwargs)
        for name, value in (("PINNED_ROBOCASA_COMMIT", host.commit), ("PINNED_ROBOSUITE_COMMIT", host.robosuite_commit)):
            patcher = patch.object(robocasa365, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return host


class FixtureSourcesTest(unittest.TestCase):
    """The vendored upstream files are the pinned ones, byte for byte, and say what the adapter relies on."""

    def test_vendored_sources_match_their_manifest_and_the_pins(self):
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        for tree, entry in manifest.items():
            listed = set(entry["files"])
            present = {str(path.relative_to(fx.FIXTURES / tree)) for path in (fx.FIXTURES / tree).rglob("*")
                       if path.is_file() and "__pycache__" not in path.parts}
            self.assertEqual(present, listed, tree)
            for name, digest in entry["files"].items():
                self.assertEqual(fx.sha(fx.FIXTURES / tree / name), digest, name)
        from oeh_policy import robocasa365 as policy
        pinned = pins()
        self.assertEqual(manifest["robocasa"]["commit"], robocasa365.PINNED_ROBOCASA_COMMIT)
        self.assertEqual(manifest["robosuite"]["commit"], robocasa365.PINNED_ROBOSUITE_COMMIT)
        self.assertEqual((policy.ROBOCASA_COMMIT, policy.ROBOSUITE_COMMIT),
                         (robocasa365.PINNED_ROBOCASA_COMMIT, robocasa365.PINNED_ROBOSUITE_COMMIT))
        self.assertEqual((pinned["PIN_ROBOCASA365"], pinned["PIN_ROBOSUITE_RC365"], pinned["PIN_XPL"]),
                         (manifest["robocasa"]["commit"], manifest["robosuite"]["commit"], manifest["OpenWAM"]["commit"]))
        # OpenWAM's setup_env.sh installs the same two commits (ops/pod/44_robocasa365.sh refuses another).
        setup = (fx.FIXTURES / "OpenWAM/benchmarks/robocasa365/setup_env.sh").read_text()
        self.assertIn(f'\nROBOCASA_COMMIT="{robocasa365.PINNED_ROBOCASA_COMMIT}"\n', setup)
        self.assertIn(f'\nROBOSUITE_COMMIT="{robocasa365.PINNED_ROBOSUITE_COMMIT}"\n', setup)

    def test_vendored_sources_match_pinned_checkouts_when_available(self):
        """Compared byte for byte with the checkouts these variables name; the trees none names are not compared."""
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        roots = {"OpenWAM": os.environ.get("OEH_TEST_OPENWAM_ROOT"),
                 "robocasa": os.environ.get("OEH_TEST_ROBOCASA365_ROOT"),
                 "robosuite": os.environ.get("OEH_TEST_ROBOSUITE_RC365_ROOT")}
        if not any(roots.values()):
            self.skipTest("set OEH_TEST_OPENWAM_ROOT / OEH_TEST_ROBOCASA365_ROOT / OEH_TEST_ROBOSUITE_RC365_ROOT for the "
                          "upstream byte comparison")
        for tree, root in roots.items():
            if not root:
                continue
            head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True)
            if head.returncode == 0:
                self.assertEqual(head.stdout.strip(), manifest[tree]["commit"], tree)
            for name in manifest[tree]["files"]:
                if name == "LICENSE" and not (Path(root) / name).exists():
                    continue  # sparse checkouts may leave the license out
                self.assertEqual((Path(root) / name).read_bytes(), (fx.FIXTURES / tree / name).read_bytes(), name)

    def test_server_entry_matches_openwams_deploy_server(self):
        """oeh_eval.robocasa365_server (libero_openwam) replaces the module-level build_server_from_config, parses
        the argv with the module's own `_build_argparser` and calls `main(argv)`; the fake matches the real one, and
        run_eval.sh serves the checkpoint with the path flags only."""
        import ast
        from oeh_eval.robocasa365_server import main
        from oeh_eval.libero_openwam import main as libero_main
        self.assertIs(main, libero_main)
        source = (fx.FIXTURES / "OpenWAM/openwam/deploy/server.py").read_text()
        functions = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([arg.arg for arg in functions["build_server_from_config"].args.args],
                         ["cfg", "ckpt_dir", "device", "ckpt_name"])
        self.assertEqual([arg.arg for arg in functions["main"].args.args], ["argv"])
        calls = [node for node in ast.walk(functions["main"]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "build_server_from_config"]
        self.assertEqual(len(calls), 1)  # a global-name call, so the module attribute swap takes effect
        self.assertEqual((calls[0].args, sorted(k.arg for k in calls[0].keywords)),
                         ([], ["cfg", "ckpt_dir", "ckpt_name", "device"]))
        self.assertIn('{"type": PONG, **self._ckpt_contract()}', source)  # the representation the client checks
        deploy = (fx.FIXTURES / "OpenWAM/scripts/deploy.py").read_text()
        self.assertIn("sys.path.insert(0, str(PROJECT_ROOT))", deploy)
        self.assertIn('sys.path.insert(0, str(PROJECT_ROOT / "third_party"))', deploy)
        self.assertIn("from openwam.deploy.server import main", deploy)
        run_eval = (fx.FIXTURES / "OpenWAM/benchmarks/robocasa365/run_eval.sh").read_text()
        command = re.search(r'setsid "\$\{SERVER_PYTHON\}" "\$\{REPO_ROOT\}/scripts/deploy.py" \\\n(.*?)>"', run_eval,
                            re.S).group(1)
        self.assertEqual(re.findall(r"--[a-z-]+", command), ["--ckpt-dir", "--ckpt-name", "--device", "--host", "--port"])
        self.assertIn('SERVER_DEVICE="${SERVER_DEVICE:-cuda:0}"', run_eval)
        self.assertEqual(robocasa365.SERVER_DEVICE, "cuda:0")

        def flags(text):
            build = next(node for node in ast.parse(text).body
                         if isinstance(node, ast.FunctionDef) and node.name == "_build_argparser")
            found = {}
            for node in ast.walk(build):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
                    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                    name = node.args[0].value
                    dest = keywords["dest"].value if "dest" in keywords else name.lstrip("-").replace("-", "_")
                    found[dest] = ast.literal_eval(keywords["default"]) if "default" in keywords else None
            return found

        real = flags(source)
        self.assertEqual(flags(fx.FAKE_SERVER), real)
        self.assertEqual(set(real) - runtime_config.SERVER_PATH_FLAGS, set(robocasa365.SERVER_DEFAULTS))
        self.assertTrue(all(value is None for value in real.values()))  # overrides: nargs="*", parsed as []
        fake = ast.parse(fx.FAKE_SERVER)
        fake_build = next(node for node in fake.body if isinstance(node, ast.FunctionDef)
                          and node.name == "build_server_from_config")
        self.assertEqual([arg.arg for arg in fake_build.args.args], ["cfg", "ckpt_dir", "device", "ckpt_name"])
        # The sync executor the fake reproduces: deploy.yaml runs inference_mode sync over the full chunk, whose length
        # is the checkpoint dataloader's num_frames less one, the template's max_chunk_steps.
        deploy_cfg = yaml.safe_load((fx.FIXTURES / "OpenWAM/configs/deploy.yaml").read_text())["inference"]
        self.assertEqual((deploy_cfg["inference_mode"], deploy_cfg["inference_horizon"]), ("sync", None))
        frames = yaml.safe_load((fx.FIXTURES / "OpenWAM/configs/dataloader/robocasa365.yaml").read_text())["num_frames"]
        template = json.loads(fx.TEMPLATE.read_text())
        self.assertEqual(frames - 1, template["max_chunk_steps"])
        self.assertIn(f"ROWS = {frames - 1}", fx.FAKE_SERVER)

    def test_pinned_loop_facts_the_adapter_relies_on(self):
        loop = (fx.FIXTURES / "OpenWAM/benchmarks/robocasa365/single_eval.py").read_text()
        for fact in ("obs, info = env.reset(seed=seed + trial)",
                     'success = success or bool(info.get("success", False))',
                     "if success or done or truncated:", 'print(f"[RESULT] trial={trial} success={success}")',
                     "print(f\"[eval] task={cfg.get('task')} max_steps={max_steps} (source={source})\")",
                     'print(f"Success rate: {successes}/{num_trials} => {rate * 100:.1f}%")',
                     'f"robocasa/{task}",', "enable_render=True,", "policy.reset()",
                     "from robocasa.utils.dataset_registry_utils import get_task_horizon",
                     'num_trials = int(cfg.get("num_trials", 5))', 'seed = int(cfg.get("seed", 0))'):
            self.assertEqual(loop.count(fact), 1, fact)
        for name in ("run_eval", "_build_policy", "_make_env", "_rollout", "_resolve_max_steps", "main"):
            self.assertIn(f"\ndef {name}(", loop)  # the module attributes the evaluator's hooks wrap or call
        config = POLICY_CONFIG.read_text()
        for line in ("seed: 0", "num_trials: 5", "split: pretrain", "max_steps_override: null", "request_timeout: 300"):
            self.assertEqual(config.splitlines().count(line), 1, line)
        self.assertEqual(robocasa365.yaml_scalars(config, robocasa365.CLIENT_SETTINGS),
                         {key: yaml.safe_load(config)[key] for key in robocasa365.CLIENT_SETTINGS})
        wrapper = (fx.FIXTURES / "robocasa/robocasa/wrappers/gym_wrapper.py").read_text()
        for fact in ("self.env.rng = np.random.default_rng(seed)", "is_success = self.env._check_success()",
                     'info["success"] = reward > 0', "truncated = False", "return np.copy(img[::-1, :, :])"):
            self.assertEqual(wrapper.count(fact), 1, fact)
        kitchen = (fx.FIXTURES / "robocasa/robocasa/environments/kitchen/kitchen.py").read_text()
        self.assertEqual(kitchen.count("layout_id, style_id = self.rng.choice(self.layout_and_style_ids)"), 1)
        shell = (fx.FIXTURES / "OpenWAM/benchmarks/robocasa365/single_eval.sh").read_text()
        self.assertIn('export PYTHONPATH="${REPO_ROOT}:${SCRIPT_DIR}:${PYTHONPATH:-}"', shell)
        for flag in ('--config "${policy_config}"', '--task "${task}"', '--split "${split}"', '--host "${host}"',
                     '--port "${port}"'):
            self.assertIn(flag, shell)
        self.assertEqual(re.findall(r'export (MUJOCO_GL|PYOPENGL_PLATFORM)="\$\{\w+:-(\w+)\}"', shell),
                         [("MUJOCO_GL", "egl"), ("PYOPENGL_PLATFORM", "egl")])

    def test_the_adapters_registry_reader_is_robocasas_own_lookup(self):
        """robocasa365.registry_tables reads the registry without importing robocasa; the pinned module's own
        get_task_horizon (on a fixture host's robocasa package) gives every target task the same horizon."""
        tables = robocasa365.registry_tables(fx.FIXTURES / "robocasa/robocasa/utils/dataset_registry.py")
        self.assertEqual({group: len(tasks) for group, tasks in tables["targets"].items()},
                         {"atomic_seen": 18, "composite_seen": 16, "composite_unseen": 16})
        listed = [line.strip() for line in (fx.FIXTURES / "OpenWAM/benchmarks/robocasa365/target_tasks.txt")
                  .read_text().splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual(sorted(listed), sorted(task for tasks in tables["targets"].values() for task in tasks))
        with tempfile.TemporaryDirectory() as temp:
            host = fx.build(Path(temp))
            script = ("import json, sys\nfrom robocasa.utils.dataset_registry_utils import get_task_horizon\n"
                      "print(json.dumps({task: get_task_horizon(task) for task in sys.argv[1:]}))\n")
            targets = sorted(task for tasks in tables["targets"].values() for task in tasks)
            output = subprocess.check_output([str(host.robocasa_env / "bin/python"), "-c", script, *targets],
                                             text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        self.assertEqual(json.loads(output), {task: tables["horizons"][task] for task in targets})
        self.assertEqual(tables["horizons"][fx.TASK], fx.HORIZON)


class LauncherTest(unittest.TestCase):
    def test_runtime_policy_config_sets_the_case_seed_and_one_trial_only(self):
        template = POLICY_CONFIG.read_text()
        text = robocasa365_launch.runtime_policy_config(template, {"seed": 7, "num_trials": 1})
        self.assertEqual(yaml.safe_load(text), {**yaml.safe_load(template), "seed": 7, "num_trials": 1})
        changed = [(old, new) for old, new in zip(template.splitlines(), text.splitlines()) if old != new]
        self.assertEqual(changed, [("num_trials: 5", "num_trials: 1"), ("seed: 0", "seed: 7")])
        for values, message in (({"task": "CloseFridge"}, "sets only"), ({"seed": "7"}, "must be an integer"),
                                ({"seed": True}, "must be an integer")):
            with self.assertRaisesRegex(ValueError, message):
                robocasa365_launch.runtime_policy_config(template, values)
        for edited, count in ((template.replace("seed: 0\n", ""), 0), (template + "seed: 1\n", 2)):
            with self.assertRaisesRegex(ValueError, f"has {count} top-level `seed:` lines"):
                robocasa365_launch.runtime_policy_config(edited, {"seed": 0})

    def test_client_argv_is_single_eval_shs_through_the_condition_module(self):
        client = {"python": "/envs/robocasa365/bin/python", "module": "oeh_policy.robocasa365_runner",
                  "task": "OpenDrawer", "split": "pretrain", "prefix": ["taskset", "-c", "0-7"]}
        self.assertEqual(robocasa365_launch.client_argv(client, Path("/attempt/robocasa365-policy-config.yml"), 5123),
                         ["taskset", "-c", "0-7", "/envs/robocasa365/bin/python", "-m", "oeh_policy.robocasa365_runner",
                          "--config", "/attempt/robocasa365-policy-config.yml", "--task", "OpenDrawer", "--split",
                          "pretrain", "--host", "127.0.0.1", "--port", "5123"])

    def test_client_environment_mirrors_single_eval_sh(self):
        spec = {"client": {"pythonpath": ["/OpenWAM", "/OpenWAM/benchmarks/robocasa365"],
                           "environment": {"MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "0"},
                           "unset": ["OEH_CODEX_HOME", "OEH_EVAL_EXPECTED_POLICY_RUNTIME"]}}
        env = robocasa365_launch.client_environment(spec, {"PYTHONPATH": "/extra", "OEH_CODEX_HOME": "/codex",
                                                           "OEH_EVAL_EXPECTED_POLICY_RUNTIME": "{}", "PATH": "/bin"})
        self.assertEqual(env, {"PATH": "/bin", "MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": "0",
                               "PYTHONPATH": "/OpenWAM:/OpenWAM/benchmarks/robocasa365:/extra"})
        self.assertEqual(robocasa365_launch.client_environment(spec, {})["PYTHONPATH"],
                         "/OpenWAM:/OpenWAM/benchmarks/robocasa365")


class LoaderTest(PinnedHost, unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = self.pinned_host(self.base / "host")

    def config(self, name="campaign.json", conditions=None, **kwargs):
        return fx.campaign(self.host, conditions or {"openwam_direct": fx.condition(self.host, "openwam_direct")},
                           self.base / name, **kwargs)

    def edited(self, name, edit):
        data = json.loads(self.config().read_text())
        edit(data)
        path = self.base / name
        path.write_text(json.dumps(data))
        return path

    def test_campaign_binds_exactly_one_frozen_panel_case(self):
        config = load_config(self.config())
        self.assertEqual((config.task, config.seeds, config.panel.case_id), (fx.TASK, (fx.SEED,), fx.CASE))
        setting = lambda key, value: lambda data: data["benchmark_settings"].update({key: value})
        for name, edit, message in (
                ("limit", setting("native_step_limit", 400), "native_step_limit differs from the frozen panel case"),
                ("group", setting("group", "composite_seen"), "group differs from the frozen panel case"),
                ("task", setting("task", "CloseFridge"), "task differs from the frozen panel case"),
                ("unknown-group", setting("group", "atomic"), "group must be one of"),
                ("trials", setting("num_trials", 50), r"one native episode per attempt \(num_trials 1\)"),
                ("split", setting("split", "target"), "benchmark split pretrain"),
                ("prefix", setting("client_prefix", "nice"), "client_prefix must be a list"),
                ("seeds", lambda data: data.update(seeds=[1]), "seeds must be exactly"),
                ("panel", lambda data: data.pop("task_panel"), "task panel"),
                ("robosuite", lambda data: data.pop("robosuite_root"), "name robosuite_root"),
                ("adapter", lambda data: data.update(adapter="robotwin"), "expected v3 RoboCasa365 campaign")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                robocasa365.RoboCasa365Config.load(self.edited(f"{name}.json", edit))

    def test_only_the_unmodified_pins_run(self):
        path = self.config()
        for name, message in (("PINNED_ROBOCASA_COMMIT", "robocasa source must be the unmodified pin"),
                              ("PINNED_ROBOSUITE_COMMIT", "robosuite source must be the unmodified pin")):
            with self.subTest(name=name), patch.object(robocasa365, name, "0" * 40), \
                    self.assertRaisesRegex(ValueError, message):
                load_config(path)
        for root, relative in ((self.host.robocasa, "robocasa/wrappers/gym_wrapper.py"),
                               (self.host.robosuite, "robosuite/models/assets/grippers/panda_gripper.xml")):
            with self.subTest(root=root.name):
                file = root / relative
                original = file.read_bytes()
                file.write_bytes(original + b"\n# locally patched\n")
                with self.assertRaisesRegex(ValueError, f"{root.name} checkout has tracked modifications"):
                    load_config(path).freeze_shared()
                file.write_bytes(original)
        self.assertEqual(load_config(path).freeze_shared()["native_step_limit"], fx.HORIZON)

    def test_step_limit_task_and_horizon_come_from_the_pinned_files(self):
        path = self.config("limit.json", panel_edit=lambda case: case.update(native_step_limit=400),
                           settings={"native_step_limit": 400})
        with self.assertRaisesRegex(ValueError, f"differs from RoboCasa's horizon {fx.HORIZON} for {fx.TASK}"):
            load_config(path).freeze_shared()
        path = self.config("group.json", panel_edit=lambda case: case.update(group="composite_seen"),
                           settings={"group": "composite_seen"})
        with self.assertRaisesRegex(ValueError, f"{fx.TASK} is not one of RoboCasa365's composite_seen target tasks"):
            load_config(path).freeze_shared()
        client = self.host.client_dir / "policy_config.yml"
        client.write_text(client.read_text().replace("max_steps_override: null", "max_steps_override: 20"))
        with self.assertRaisesRegex(ValueError, "sets max_steps_override"):
            load_config(self.config()).freeze_shared()
        client.write_text(client.read_text() + "request_timeout: 30\n")
        with self.assertRaisesRegex(ValueError, "one top-level scalar line `request_timeout: ...`"):
            load_config(self.config()).freeze_shared()

    def plan(self, config, condition_id="openwam_direct"):
        return AttemptPlan(f"oeheval-{fx.TASK}-0-{condition_id}", "development", config.scenario(0, condition_id),
                           config.conditions[condition_id], self.base / "attempt")

    def test_preflight_names_what_a_direct_condition_lacks(self):
        good = fx.condition(self.host, "openwam_direct")
        config = load_config(self.config())
        self.assertEqual(config.make_scenario().preflight(self.plan(config)), [])
        for name, edit, issue in (
                ("fields", lambda row: row["inputs"].update(action_fields=fx.ACTION_FIELDS[:4]), "action fields must be"),
                ("limits", lambda row: row["inputs"]["action_limits"].update(finite=False), "action limits must freeze"),
                ("observations", lambda row: row["inputs"].update(permitted_observations=["vision", "state"]),
                 "permitted observations must be exactly"),
                ("chunk", lambda row: row["budgets"].update(max_chunk_steps=32), "max_chunk_steps must be 1"),
                ("ready", lambda row: row["budgets"].update(server_ready_seconds=240), "server_ready_seconds (<"),
                ("compute", lambda row: row["compute"].update(driver_version="FILL_DRIVER"), "identities must be frozen"),
                ("gpu", lambda row: row["compute"].update(env_gpu=-1), "frozen policy_gpu/env_gpu"),
                ("dir", lambda row: row["policy"].update(dir=str(self.host.openwam / "benchmarks")), "policy.dir must be"),
                ("env", lambda row: row["policy"].update(eval_env=str(self.base)), "client env (policy.eval_env)"),
                ("evidence", lambda row: row["evidence_requirements"].remove("runner_log"), "evidence requirements"),
                ("brain", lambda row: row["model"].update(gpt_model_id="slow-brain"), "no hybrid slow brain"),
                ("teacher", lambda row: row["model"].update(teacher_model_id="t", teacher_provider="p",
                                                            teacher_inputs=["x"], usage_source="u"),
                 "only the review OEH condition has a teacher")):
            with self.subTest(name=name):
                row = json.loads(json.dumps(good))
                edit(row)
                config = load_config(self.config(f"{name}.json", {"openwam_direct": row}))
                issues = config.make_scenario().preflight(self.plan(config))
                self.assertTrue(any(issue in item for item in issues), (issue, issues))
        missing = json.loads(json.dumps(good))
        (self.host.checkpoint / fx.WEIGHTS).rename(self.host.checkpoint / "weights.bin")
        config = load_config(self.config("weights.json", {"openwam_direct": missing}))
        self.assertIn("checkpoint_dir must hold config.yaml, normalization_stats.npy and one "
                      "checkpoint_step_*.safetensors", config.make_scenario().preflight(self.plan(config)))

    def test_a_frozen_review_config_must_name_this_campaign(self):
        kernel = self.base / "oeh-kernel"
        kernel.write_bytes(b"fixture kernel: the attempts stop at preflight")
        frozen = fx.oeh_config(self.host, self.base / "review.frozen.json", kernel=str(kernel),
                               teacher_url="http://127.0.0.1:9/v1")
        data = json.loads(frozen.read_text())
        condition = fx.condition(self.host, "oeh", policy_config=frozen)

        def issues(cfg, row=None, name="review.json"):
            path = self.base / f"edited-{name}"
            path.write_text(json.dumps(cfg))
            row = json.loads(json.dumps(row or condition))
            row["configuration"]["policy_config"] = str(path)
            config = load_config(self.config(name, {"openwam_oeh_review": row}))
            return config.make_scenario().preflight(self.plan(config, "openwam_oeh_review"))

        self.assertEqual(issues(data), [])
        native = lambda **values: {**data, "robocasa365": {**data["robocasa365"], **values}}
        for name, cfg, issue in (
                ("task", native(task="CloseFridge"), "robocasa365.task differs from the campaign"),
                ("seed", native(seed=3), "robocasa365.seed differs from the campaign"),
                ("split", native(split="target"), "robocasa365.split differs from the campaign"),
                ("port", native(port=8848), "must not pin the per-attempt server host/port"),
                ("root", native(openwam_root=str(self.base)), "robocasa365.openwam_root differs from the campaign"),
                ("loop", native(official_eval_path=str(self.base / "single_eval.py")),
                 "robocasa365.official_eval_path differs from the campaign"),
                ("commit", native(source_commit="0" * 40), "names another robocasa source commit"),
                ("review-task", {**data, "review": {**data["review"], "task": "CloseFridge"}},
                 "review.task differs from the campaign's task"),
                ("output", {**data, "output": "runtime"}, "output must be an absolute path"),
                ("mode", {**data, "mode": "fast"}, "RoboCasa365 runs OEH's review mode only"),
                ("embodiment", {**data, "embodiment": "dual_arm_ee16"}, "embodiment profile must be mobile_arm_eef12"),
                ("limit", {**data, "native_step_limit": 450}, "step limit differs from the campaign"),
                ("weights", {**data, "checkpoint_sha256": "0" * 64}, "checkpoint differs from the condition's"),
                ("kernel", {**data, "kernel": str(self.base / "missing-kernel")}, "OEH kernel named by the policy"),
                ("entry", {**data, "identity_files": {key: value for key, value in data["identity_files"].items()
                                                      if not key.endswith("/robocasa365_entry.py")}},
                 "does not pin oeh_policy/robocasa365_entry.py")):
            with self.subTest(name=name):
                found = issues(cfg, name=f"{name}.json")
                self.assertTrue(any(issue in item for item in found), (issue, found))
        teacher = data["review"]["teacher"]
        self.assertEqual(issues({**data, "review": {**data["review"], "teacher": {
            **teacher, "api_key_file": str(self.base / "missing.env")}}}, name="key.json"),
            [f"the review teacher's credential file {str(self.base / 'missing.env')!r} does not exist on this host"])
        unnamed = json.loads(json.dumps(condition))
        del unnamed["model"]["teacher_model_id"]
        self.assertEqual(issues(data, unnamed, "unnamed.json"), [
            "model.teacher_model_id None must name the frozen review teacher's model 'synthetic-teacher' (and only a "
            "review condition has one)"])
        stale = json.loads(json.dumps(condition))
        stale["configuration"]["configuration_ref"] = "0" * 64
        self.assertIn("configuration_ref differs from the frozen OEH policy config's sha256",
                      issues(data, stale, "stale.json"))
        with patch("oeh_eval.robocasa365.reviewable", lambda: ("robodojo",)):  # the registry gates the mode
            self.assertTrue(any("where the registry marks it reviewable" in item for item in issues(data)))


class JudgeTest(PinnedHost, unittest.TestCase):
    """Success is the native record's (success OR-accumulated over the steps, as `_rollout` counts it); the runner
    log's horizon, result and rate lines must agree with it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = self.pinned_host(self.base / "host")
        self.config = load_config(fx.campaign(self.host, {"openwam_direct": fx.condition(self.host, "openwam_direct")},
                                              self.base / "campaign.json"))
        self.plan = AttemptPlan(f"oeheval-{fx.TASK}-0-openwam_direct", "development",
                                self.config.scenario(0, "openwam_direct"), self.config.conditions["openwam_direct"],
                                self.base / "attempt")
        self.plan.output.mkdir()
        self.config.runs[self.plan.attempt_id] = self.plan.attempt_id + ".r0123abcd"  # what launch() records

    def write(self, *, success=True, steps=6, log=None, **native):
        data = {"schema": NATIVE_SCHEMA, "task": fx.TASK, "split": "pretrain", "requested_seed": 0, "num_trials": 1,
                "max_steps": fx.HORIZON, "policy_route": "direct",
                "resets": [{"seed": 0, "layout_id": 9, "style_id": 7}], "policy_resets": 1, "acts": steps,
                "native_steps": steps, "success": success, "first_success_step": steps if success else None,
                "done": False, "truncated": False, "returned_successes": int(success), "instruction": fx.INSTRUCTION,
                "cwd": str(self.host.openwam), **native}
        (self.plan.output / "native-episode.json").write_text(json.dumps(data))
        lines = log if log is not None else [f"[eval] task={fx.TASK} max_steps={fx.HORIZON} (source=RoboCasa registry)",
                                             f"[RESULT] trial=0 success={success}",
                                             f"Success rate: {int(success)}/1 => {100.0 * success:.1f}%"]
        (self.plan.output / "runner.log").write_text("\n".join(lines) + "\n")
        return self.plan.output / "native-episode.json"

    def judge(self, path):
        return self.config.make_judge().read_native(self.plan, path)

    def test_success_and_failure_are_read_from_the_native_record(self):
        outcome = self.judge(self.write())
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score, outcome.actual_layout), (True, 1.0, "seed=0 layout=9 style=7"))
        self.assertEqual(outcome.evidence_path, self.plan.output / "native-episode.json")
        for kwargs in ({"steps": fx.HORIZON}, {"steps": 40, "done": True}, {"steps": 40, "truncated": True}):
            with self.subTest(**kwargs):
                outcome = self.judge(self.write(success=False, **kwargs))
                self.assertTrue(outcome.valid, outcome.reason)
                self.assertIs(outcome.success, False)

    def test_inconsistent_or_missing_evidence_is_unjudged(self):
        log = lambda *lines: {"log": list(lines)}
        horizon = f"[eval] task={fx.TASK} max_steps={fx.HORIZON} (source=RoboCasa registry)"
        cases = {"requested_seed is 1": dict(requested_seed=1),
                 "policy_route is 'oeh'": dict(policy_route="oeh"),
                 "max_steps is 400": dict(max_steps=400),
                 "policy_resets is 2": dict(policy_resets=2),
                 "one environment reset on the case's native seed 0": dict(resets=[{"seed": 1, "layout_id": 1,
                                                                                  "style_id": 1}]),
                 "recorded no kitchen layout and style": dict(resets=[{"seed": 0, "layout_id": None,
                                                                      "style_id": None}]),
                 "boolean whose count": dict(returned_successes=0),
                 "one policy act per environment step": dict(acts=5),
                 "ends at its first successful step": dict(first_success_step=3),
                 "runs to the horizon unless the environment ended it": dict(success=False, steps=40),
                 "official horizon line once": log("[eval] task=OpenDrawer max_steps=20 (source=max_steps_override)",
                                                   "[RESULT] trial=0 success=True", "Success rate: 1/1 => 100.0%"),
                 "disagrees with the native success": log(horizon, "[RESULT] trial=0 success=False",
                                                          "Success rate: 1/1 => 100.0%"),
                 "is not 1/1": log(horizon, "[RESULT] trial=0 success=True", "Success rate: 1/5 => 20.0%")}
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                outcome = self.judge(self.write(**kwargs))
                self.assertFalse(outcome.valid)
                self.assertIn(reason, outcome.reason)
        (self.plan.output / "native-episode.json").unlink()
        self.assertIn("native-episode.json", self.judge(None).reason)

    def test_an_attempt_this_process_never_launched_is_unjudged(self):
        path = self.write()
        del self.config.runs[self.plan.attempt_id]
        outcome = self.judge(path)
        self.assertFalse(outcome.valid)
        self.assertIn(f"no execution of {self.plan.attempt_id} was launched", outcome.reason)


class RoboCasa365CampaignTest(PinnedHost, unittest.TestCase):
    """Real launcher, server entry, client, pinned loop, released client and gym wrapper; fake kitchen and model."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def host(self, **kwargs):
        return self.pinned_host(self.base / "host", **kwargs)

    def run_campaign(self, host, conditions, name="out", **kwargs):
        path = fx.campaign(host, conditions, self.base / f"{name}.json", **kwargs)
        return run_campaign(load_config(path), self.base / name), self.base / name

    def attempt(self, root, row):
        return root / "attempts" / row["attempt_id"]

    def direct(self, host):
        return {"openwam_direct": fx.condition(host, "openwam_direct")}

    def test_direct_condition_runs_the_pinned_loop_and_is_judged_from_the_native_record(self):
        host = self.host()
        report, root = self.run_campaign(host, self.direct(host))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], True)
        self.assertEqual(row["native"]["actual_layout"], scene(0))  # what the seeded reset drew
        attempt = self.attempt(root, row)
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["native_steps"], native["acts"], native["first_success_step"], native["policy_route"]),
                         (6, 6, 6, "direct"))
        self.assertEqual((native["instruction"], native["max_steps"], native["requested_seed"]),
                         (fx.INSTRUCTION, fx.HORIZON, 0))
        events = rows(attempt / "evidence/policy_events")
        kinds = collections.Counter(event["kind"] for event in events)
        for kind, count in (("observation", 6), ("action_proposed", 6), ("native_step_completed", 6),
                            ("native_reset_completed", 1), ("initial_layout", 1)):
            self.assertEqual(kinds[kind], count, kind)
        self.assertNotIn("action_executed", kinds)  # no OEH receipt exists in the direct condition
        observation = next(event["payload"] for event in events if event["kind"] == "observation")
        self.assertEqual(observation["fields"], ["instruction", "state", "vision"])
        self.assertEqual(set(observation["descriptor"]["vision"]), CAMERAS)
        self.assertEqual(set(observation["descriptor"]["state"]), STATE)
        self.assertNotIn("policy_input_sha256", observation)
        layout = next(event["payload"] for event in events if event["kind"] == "initial_layout")
        self.assertEqual([layout["layout_id"], layout["style_id"]], list(fx.expected_scene(0)))
        text = (attempt / "evidence/policy_events").read_text()
        for secret in ("EVALUATOR_ONLY", "obj_pos", "fixture_object_refs"):
            self.assertNotIn(secret, text)  # the kitchen's own state never reaches the policy record
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["entry"], env["differences"]), (runtime_config.LIBERO_CLIENT_ENTRY, []))
        resolved = env["effective"]["resolved"]
        self.assertEqual((resolved["max_steps"], resolved["max_steps_source"], resolved["native_seeds"]),
                         (fx.HORIZON, "RoboCasa registry", [0]))
        self.assertEqual((resolved["robocasa_root"], resolved["robosuite_root"], resolved["cwd"]),
                         (str(host.robocasa), str(host.robosuite), str(host.openwam)))
        self.assertEqual((env["effective"]["seed"], env["effective"]["num_trials"], env["effective"]["task"]),
                         (0, 1, fx.TASK))
        server = json.loads((attempt / "evidence/runtime_config_policy").read_text())
        self.assertEqual((server["entry"], server["differences"]), ("openwam_server", []))
        built = server["constructor_args"]
        self.assertEqual((built["ckpt_name"], built["device"], built["deploy_config"]),
                         (fx.WEIGHTS, "cuda:0", str(host.openwam / "configs/deploy.yaml")))
        self.assertEqual(built["server_args"], robocasa365.SERVER_DEFAULTS)  # run_eval.sh's: no inference flag
        spec = json.loads((attempt / "evidence/robocasa365_launch").read_text())
        self.assertIn("OEH_CODEX_HOME", spec["server"]["unset"])
        self.assertIn("OEH_CODEX_HOME", spec["client"]["unset"])
        self.assertEqual(spec["client"]["environment"]["MUJOCO_GL"], "egl")
        launcher = json.loads((attempt / "evidence/launcher_report").read_text())
        self.assertEqual((launcher["status"], launcher["client"]["returncode"]), (0, 0))
        self.assertEqual(launcher["server"]["pong"], {"type": "pong", "representation": "robocasa365"})
        policy_config = (attempt / "evidence/runtime_policy_config").read_text()
        self.assertEqual(yaml.safe_load(policy_config), {**yaml.safe_load(POLICY_CONFIG.read_text()), "num_trials": 1})
        wire = [message["type"] for message in rows(attempt / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset"] + ["obs"] * 6)  # nothing carries success
        log = (attempt / "evidence/runner_log").read_text()
        self.assertIn(f"[eval] task={fx.TASK} max_steps={fx.HORIZON} (source=RoboCasa registry)", log)

    @needs_kernel
    def test_direct_and_oeh_review_are_one_matched_pair(self):
        """The review condition is the direct condition's loop with the released client wrapped in OEH's review
        endpoint: decision 0 keeps OpenWAM's rows (3), decision 1 edits two rows 1 cm higher with the base held still,
        decision 2 keeps OpenWAM's rows again; the kitchen succeeds after its 6th step in both conditions."""
        from oeh_policy.action_space import RC365_HOLD
        from oeh_policy.teacher import task_context
        host = self.host()
        teacher = fx.Teacher([lambda packet: fx.decision(packet, "student", 3),
                              lambda packet: fx.decision(packet, "edit", 2, delta=(0, 0, 0.01)),
                              lambda packet: fx.decision(packet, "student", 3)])
        self.addCleanup(teacher.close)
        review = fx.oeh_config(host, self.base / "review.frozen.json", kernel=KERNEL, teacher_url=teacher.url)
        report, root = self.run_campaign(
            host, {**self.direct(host), "openwam_oeh_review": fx.condition(host, "oeh", policy_config=review)},
            comparisons=PAIR)
        attempts = {row["condition"]: row for row in report["attempts"]}
        for row in attempts.values():
            log = (self.attempt(root, row) / "evidence/runner_log").read_text()
            self.assertEqual(row["status"], "completed", (row["condition"], row["status_reason"], log[-3000:]))
            self.assertIs(row["native"]["success"], True)
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_review"]
        self.assertEqual((pair["status"], pair["actual_layout"]), ("matched", scene(0)), pair)
        self.assertIs(pair["initial_observation_identical"], True)
        # Proposed rows: 3 + 2 + 3; the kitchen succeeded on the first row of the third decision.
        self.assertEqual((pair["action_counts"], pair["action_parity_first_divergence"]), ([6, 8], 3))
        direct, oeh = (self.attempt(root, attempts[name]) for name in ("openwam_direct", "openwam_oeh_review"))
        # One fresh full chunk per decision: the runtime's start resets the server, then each decision resets it and
        # reads 32 rows through the released client on that decision's observation.
        wire = collections.Counter(message["type"] for message in rows(oeh / "fake-server-wire.jsonl"))
        self.assertEqual(wire, {"ping": 2, "reset": 4, "obs": 96})
        self.assertEqual(collections.Counter(message["type"] for message in rows(direct / "fake-server-wire.jsonl")),
                         {"ping": 2, "reset": 1, "obs": 6})
        events = rows(oeh / "evidence/policy_events")
        payloads = lambda kind: [event["payload"] for event in events if event["kind"] == kind]
        executed = [event["action"] for event in payloads("action_executed")]
        proposed = [event["action"] for event in rows(direct / "evidence/policy_events")
                    if event["kind"] == "action_proposed" for event in [event["payload"]]]
        self.assertEqual(executed[:3], proposed[:3])  # OpenWAM's own rows, base motion included
        self.assertTrue(all(row[7:] == [0.25, 0.0, 0.0, 0.0, -1.0] for row in executed[:3]))
        self.assertTrue(all(row[7:] == list(RC365_HOLD) for row in executed[3:5]))  # corrections never move the base
        self.assertEqual([round(row[2], 4) for row in executed[3:5]], [0.08, 0.1])  # +1 cm over two OpenWAM rows
        self.assertEqual(executed[5][7:], [0.25, 0.0, 0.0, 0.0, -1.0])
        self.assertEqual(len(payloads("teacher_packet")), 3)
        self.assertEqual([item["intent"]["mode"] for item in payloads("teacher_decision")], ["student", "edit", "student"])
        self.assertEqual(payloads("native_terminal_observed"), [{"native_steps": 6, "native_step_limit": fx.HORIZON,
                                                                 "reason": "native_success"}])
        observed = [item["policy_input_sha256"] for item in payloads("observation")]
        self.assertEqual(observed, [item["sha256"] for item in payloads("policy_input")])
        self.assertEqual([item["sha256"] for item in payloads("native_step_completed")],
                         [item["sha256"] for item in payloads("action_executed")])
        summary = next(event["payload"] for event in rows(oeh / "events.jsonl") if event["kind"] == "evidence_summary")
        self.assertEqual((summary["oeh_receipts"], summary["executed_actions"], summary["consistency_issues"]),
                         (6, 6, []))
        native = json.loads((oeh / "evidence/native_result").read_text())
        self.assertEqual((native["policy_route"], native["native_steps"], native["acts"]), ("oeh", 6, 6))
        seal = json.loads((oeh / "evidence/oeh_runtime_seal").read_text())
        self.assertIn("events.jsonl", seal["files"])
        run = attempts["openwam_oeh_review"]["run_id"]
        self.assertTrue(any(path.name.startswith(run + "-") for path in (self.base / "review.frozen-runtime").iterdir()))
        # Both conditions ran the same loop on the same configuration and the same server build.
        views = [json.loads((attempt / "evidence/runtime_config_env").read_text())["effective"] for attempt in
                 (direct, oeh)]
        self.assertEqual({key: value for key, value in views[0].items() if key not in ("port",)},
                         {key: value for key, value in views[1].items() if key not in ("port",)})
        servers = [json.loads((attempt / "evidence/runtime_config_policy").read_text())["constructor_args"]
                   for attempt in (direct, oeh)]
        self.assertEqual({key: value for key, value in servers[0].items() if key not in ("host", "port")},
                         {key: value for key, value in servers[1].items() if key not in ("host", "port")})
        # The teacher saw the released client's views, the arm, the base and OpenWAM's chunk; never the kitchen's
        # own state, the layout, the seed's scene or the key.
        self.assertEqual(teacher.gets, ["/v1/models/synthetic-teacher"])
        packets = teacher.packets()
        self.assertEqual(len(packets), 3)
        first = packets[0]
        self.assertEqual((first["instruction"], first["task_context"]),
                         (fx.INSTRUCTION, task_context(fx.TASK, "robocasa365")))
        self.assertEqual((first["student_proposal"]["rows"], first["max_episode_steps"]), (32, fx.HORIZON))
        self.assertGreater(first["student_proposal"]["base_motion"]["forward_m"], 0)
        self.assertIn("mobile_base", first)
        for body in teacher.requests:
            images = [part for item in body["input"] if isinstance(item.get("content"), list)
                      for part in item["content"] if part.get("type") == "input_image"]
            self.assertLessEqual(len(images), 3 * len(teacher.requests))
        requests = json.dumps(teacher.requests)
        for secret in ("EVALUATOR_ONLY", "obj_pos", "layout_id", "style_id", fx.KEY):
            self.assertNotIn(secret, requests)
        for path in [*root.rglob("*"), *(self.base / "review.frozen-runtime").rglob("*")]:
            if path.is_file():
                self.assertNotIn(fx.KEY.encode(), path.read_bytes(), path)

    def test_failed_episode_runs_to_the_horizon_and_is_judged_fail(self):
        host = self.host(success_after=None, horizons={fx.TASK: 5})
        report, root = self.run_campaign(host, self.direct(host))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], False)
        attempt = self.attempt(root, row)
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["native_steps"], native["max_steps"], native["first_success_step"]), (5, 5, None))
        log = (attempt / "evidence/runner_log").read_text()
        self.assertIn("[RESULT] trial=0 success=False", log)
        self.assertIn("Success rate: 0/1 => 0.0%", log)

    def test_a_pinned_file_edited_after_the_freeze_refuses_the_attempt(self):
        host = self.host()
        original = robocasa365.RoboCasa365Scenario.launch

        def edit_then_launch(scenario, plan, run_id, sidecar):
            wrapper = host.robocasa / "robocasa/wrappers/gym_wrapper.py"
            wrapper.write_text(wrapper.read_text() + "\n# edited after the freeze\n")
            return original(scenario, plan, run_id, sidecar)

        with patch.object(robocasa365.RoboCasa365Scenario, "launch", edit_then_launch):
            report, root = self.run_campaign(host, self.direct(host))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("robocasa:robocasa/wrappers/gym_wrapper.py", row["status_reason"])
        kinds = [event["kind"] for event in rows(self.attempt(root, row) / "events.jsonl")]
        self.assertNotIn("observation", kinds)

    def test_server_config_mismatch_refuses_before_loading_weights(self):
        host = self.host()
        original = robocasa365.RoboCasa365Scenario.expected_policy_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "device": "cuda:1"}

        with patch.object(robocasa365.RoboCasa365Scenario, "expected_policy_runtime", drifted):
            report, root = self.run_campaign(host, self.direct(host))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("device: ran 'cuda:0', frozen 'cuda:1'", row["status_reason"])
        attempt = self.attempt(root, row)
        self.assertFalse((attempt / "fake-server-env.json").exists())  # refused before build_server_from_config ran
        self.assertIn("effective OpenWAM server config differs", (attempt / "evidence/policy_server_log").read_text())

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
            report, _ = self.run_campaign(host, self.direct(host))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertTrue(row["native"]["valid"])
        self.assertIn("simulator step records differ from the native step count", row["status_reason"])
        self.assertIn("simulator steps differ from the recorded action_proposed actions", row["status_reason"])

    def test_native_result_without_policy_evidence_is_invalid_evidence(self):
        host = self.host()
        real = campaign_module._run_command

        def drop_sidecar(command, *, cwd, env, timeout, log_path):
            result = real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            Path(env["OEH_EVAL_EVENTS"]).unlink()
            return result

        with patch.object(campaign_module, "_run_command", side_effect=drop_sidecar):
            report, _ = self.run_campaign(host, self.direct(host))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertIn("missing required evidence: initial_observation", row["status_reason"])

    def test_an_oeh_config_the_runner_refuses_stops_before_the_loop(self):
        """The runner validates the frozen review config in the client process, before the pinned loop starts: a
        kernel that is no longer the frozen one is a refusal to start (infrastructure), never an episode."""
        host = self.host()
        kernel = self.base / "oeh-kernel"
        kernel.write_bytes(b"fixture kernel")
        review = fx.oeh_config(host, self.base / "review.frozen.json", kernel=str(kernel),
                               teacher_url="http://127.0.0.1:9/v1")
        kernel.write_bytes(b"another kernel")
        report, root = self.run_campaign(host, {"openwam_oeh_review": fx.condition(host, "oeh", policy_config=review)})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("refused to start: OEH policy configuration rejected: runtime identity mismatch",
                      row["status_reason"])
        attempt = self.attempt(root, row)
        self.assertEqual(rows(attempt / "fake-server-wire.jsonl"), [{"type": "ping", "sha256": rows(
            attempt / "fake-server-wire.jsonl")[0]["sha256"]}])  # the launcher's readiness ping only

    def test_leftovers_named_after_the_same_execution_refuse_it(self):
        host = self.host()
        kernel = self.base / "oeh-kernel"
        kernel.write_bytes(b"fixture kernel: the attempt stops at preflight")
        review = fx.oeh_config(host, self.base / "review.frozen.json", kernel=str(kernel),
                               teacher_url="http://127.0.0.1:9/v1")
        attempt_id = f"oeheval-{fx.TASK}-0-openwam_oeh_review"
        run = attempt_id + ".r0badc0de"
        output = (self.base / "out" / "attempts" / attempt_id).resolve()
        runtime = (self.base.resolve() / "review.frozen-runtime" /
                   f"{run}-{hashlib.sha256(str(output).encode()).hexdigest()[:12]}")
        runtime.mkdir(parents=True)
        with patch.object(campaign_module, "_execution_id", lambda attempt: run):
            report, _ = self.run_campaign(host, {"openwam_oeh_review": fx.condition(host, "oeh",
                                                                                     policy_config=review)})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn(f"already exists: {runtime}", row["status_reason"])

    def test_one_failing_condition_keeps_the_others(self):
        host = self.host()
        broken = fx.condition(host, "oeh", policy_config=self.base / "missing.frozen.json")
        report, _ = self.run_campaign(host, {**self.direct(host), "openwam_oeh_review": broken})
        statuses = {row["condition"]: row["status"] for row in report["attempts"]}
        self.assertEqual(statuses, {"openwam_direct": "completed", "openwam_oeh_review": "preflight_failed"})

    @pytest.mark.slow  # a six-second wall-clock wait; the pair test above stays in the fast set
    def test_wall_clock_limit_stops_both_processes(self):
        host = self.host(success_after=None, step_seconds=0.05)  # 750 steps would take 38 s
        conditions = self.direct(host)
        conditions["openwam_direct"]["budgets"].update(wall_seconds=6, server_ready_seconds=4)
        report, root = self.run_campaign(host, conditions)
        row = report["attempts"][0]
        self.assertEqual((row["status"], row["status_reason"]), ("aborted", "wall-clock timeout"))
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertEqual(launcher["stopped"], "SIGTERM")
        for pid in (launcher["server"]["pid"], launcher["client"]["pid"]):
            with self.assertRaises(ProcessLookupError):  # nothing keeps a GPU after the attempt
                os.kill(pid, 0)

    def test_server_that_never_becomes_ready_aborts_the_attempt(self):
        host = self.host()
        conditions = self.direct(host)
        conditions["openwam_direct"]["budgets"]["server_ready_seconds"] = 3
        (host.openwam / "openwam/deploy/server.py").write_text(
            "import argparse\n\n\n"
            "def build_server_from_config(cfg, ckpt_dir, device='cuda', ckpt_name=None):\n"
            "    raise RuntimeError('fixture: no GPU')\n\n\n"
            "def _build_argparser():\n    parser = argparse.ArgumentParser()\n"
            "    for flag in ('--config', '--ckpt-dir', '--ckpt-name', '--device', '--host', '--port'):\n"
            "        parser.add_argument(flag)\n    parser.add_argument('overrides', nargs='*')\n    return parser\n\n\n"
            "def main(argv=None):\n    args = _build_argparser().parse_args(argv)\n"
            "    build_server_from_config({}, args.ckpt_dir, 'cuda:0', args.ckpt_name)\n")
        report, root = self.run_campaign(host, conditions)
        row = report["attempts"][0]
        self.assertEqual(row["status"], "aborted")
        self.assertIn("runner exited 3", row["status_reason"])
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertIn("exited 1 before it was ready", launcher["server"]["failure"])
        self.assertIn("fixture: no GPU", (self.attempt(root, row) / "evidence/policy_server_log").read_text())


class ClientRefusalTest(unittest.TestCase):
    def test_the_client_needs_its_sidecar_and_the_pinned_loop(self):
        with tempfile.TemporaryDirectory() as temp:
            events = Path(temp) / "policy-events.jsonl"
            with patch.dict(os.environ, {"OEH_EVAL_EVENTS": ""}), self.assertRaisesRegex(SystemExit, "OEH_EVAL_EVENTS"):
                robocasa365_client.run([], loop_path=Path(temp) / "single_eval.py")
            with patch.dict(os.environ, {robocasa365_client.LOOP_ENV: ""}), \
                    self.assertRaisesRegex(SystemExit, robocasa365_client.LOOP_ENV):
                robocasa365_client.main([])
            environment = {"OEH_EVAL_EVENTS": str(events), runtime_config.EXPECTED_ENV: json.dumps({"seed": 0})}
            with patch.dict(os.environ, environment), self.assertRaises(SystemExit) as stopped:
                robocasa365_client.run(["--config", "x.yml"], loop_path=Path(temp) / "missing/single_eval.py")
            self.assertEqual(stopped.exception.code, 2)
            report = json.loads((Path(temp) / runtime_config.ENV_FILE).read_text())
            self.assertIn("cannot load the pinned official RoboCasa365 loop", report["refused"])
            self.assertEqual(report["expected"], {"seed": 0})
            self.assertEqual(events.read_text(), "")  # the sidecar exists, and nothing ran


class CanonicalObservationTest(unittest.TestCase):
    """One native observation is recorded, and bound to the OEH policy input, identically in every condition, whatever
    containers the gym wrapper used (it hands float32 state arrays and flipped uint8 views)."""

    def native(self, number, rgb):
        return {"video.robot0_agentview_left": rgb(0), "video.robot0_eye_in_hand": rgb(1),
                "video.robot0_agentview_right": rgb(2), "state.base_position": number([1.0, 2.0, 0.7]),
                "state.base_rotation": number([0.0, 0.0, 0.70710677, 0.70710677]),
                "state.end_effector_position_relative": number([0.5, 0.0, 0.3]),
                "state.end_effector_rotation_relative": number([1.0, 0.0, 0.0, 0.0]),
                "state.gripper_qpos": number([0.04, -0.04]), "annotation.human.task_description": fx.INSTRUCTION,
                "evaluator_only": {"layout_id": "EVALUATOR_ONLY_LAYOUT"}}

    def test_list_float64_and_float32_inputs_record_the_same_observation(self):
        import numpy as np
        from oeh_policy.contracts import observation_digest
        from oeh_policy.robocasa365 import RoboCasa365Contract

        def view(index):
            return (np.arange(6 * 5 * 3).reshape(6, 5, 3) * (index + 3) % 256).astype(np.uint8)[::-1]

        variants = {"python lists": (list, view), "float64 arrays": (lambda v: np.asarray(v, np.float64), view),
                    "float32 arrays": (lambda v: np.asarray(v, np.float32), lambda i: view(i).copy())}
        recorded = {}
        with tempfile.TemporaryDirectory() as temp:
            for index, (label, (number, rgb)) in enumerate(variants.items()):
                log = robocasa365_evidence.EvidenceLog(Path(temp) / str(index) / "policy-events.jsonl")
                projected = robocasa365_evidence.project(self.native(number, rgb), fx.INSTRUCTION)
                recorded[label] = log.observation(projected, native_step=0, bind_policy_input=True)
                log.close()
                row = rows(log.path)[0]["payload"]
                self.assertEqual(row["fields"], ["instruction", "state", "vision"])
                self.assertNotIn("EVALUATOR_ONLY", json.dumps(row))
                self.assertEqual(row["descriptor"]["state"]["gripper_qpos"]["dtype"], "float32")
                policy = RoboCasa365Contract().project_observation({"native": self.native(number, rgb),
                                                                    "instruction": fx.INSTRUCTION})
                self.assertEqual(observation_digest(policy), recorded[label][1], label)
        self.assertEqual(len(set(recorded.values())), 1, recorded)
        with self.assertRaisesRegex(ValueError, "uint8 RGB"):  # never re-typed silently
            robocasa365_evidence.project(self.native(list, lambda i: view(i).astype(np.float32)), fx.INSTRUCTION)
        with self.assertRaisesRegex(ValueError, "gripper_qpos must be 2 finite numbers"):
            robocasa365_evidence.project({**self.native(list, view), "state.gripper_qpos": [0.04]}, fx.INSTRUCTION)

    def test_the_action_record_is_the_released_clients_flat_vector(self):
        import numpy as np
        sliced = {"action.end_effector_position": np.float32([0.1, 0, 0]),
                  "action.end_effector_rotation": np.float32([0, 0, 0]), "action.gripper_close": np.float32([-1]),
                  "action.base_motion": np.float32([0.25, 0, 0, 0]), "action.control_mode": np.float32([-1])}
        flat = robocasa365_evidence.flat(sliced)
        self.assertEqual(robocasa365_evidence.action_value(flat),
                         np.float32([0.1, 0, 0, 0, 0, 0, -1, 0.25, 0, 0, 0, -1]).tolist())
        with self.assertRaisesRegex(ValueError, "has exactly"):
            robocasa365_evidence.flat({key: value for key, value in sliced.items() if key != "action.control_mode"})
        self.assertEqual(robocasa365_evidence.action_value([float("nan")] * 12)["nonfinite_action"][0], "nan")


class ExecutionModulesTest(unittest.TestCase):
    def test_campaign_identity_hashes_the_attempt_execution_path_only(self):
        with tempfile.TemporaryDirectory() as temp:
            host = fx.build(Path(temp))
            path = fx.campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")}, Path(temp) / "c.json")
            with patch.object(robocasa365, "PINNED_ROBOCASA_COMMIT", host.commit), \
                    patch.object(robocasa365, "PINNED_ROBOSUITE_COMMIT", host.robosuite_commit):
                config = load_config(path)
                package = Path(robocasa365.__file__).parent  # oeh_eval; bench_common/ is under it
                hashed = {str(Path(item).relative_to(package)) for item in config.freeze_shared()["files_sha256"]
                          if Path(item).is_relative_to(package)}
                spec = plain(config.conditions["openwam_direct"])
        self.assertEqual(hashed, {f"{name}.py" for name in robocasa365.EXECUTION_MODULES})
        self.assertLessEqual(set(robocasa365_client.EVALUATOR_MODULES), hashed)
        self.assertFalse({"report.py", "tables.py", "figures.py", "matrix.py", "matrix_emit.py"} & hashed)
        for field in REQUIRE:  # every compared field exists in the sealed spec
            self.assertIsNotNone(report_field(spec, field), field)



class RoboCasa365SharedServingTest(PinnedHost, ServiceHost, unittest.TestCase):
    """Attempts on a shared OpenWAM service (`compute.serving`): the real `oeh_eval.shared_openwam` process over the
    fixture's fake server, started with the command `oeh-eval serve-openwam` builds from the campaign config, on this
    host (one GPU's service) or in a pool (an inference pod's, found through the pool's directory; advertised here on
    loopback)."""

    def setUp(self):
        pytest.importorskip("websockets")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.host = self.pinned_host(self.base / "host")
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
        conditions = {"openwam_direct": self.shared(fx.condition(self.host, "openwam_direct"), pool)}
        report, command = self.run_shared(conditions, pool)
        [row] = report["attempts"]
        attempt = self.base / "out/attempts" / row["attempt_id"]
        self.assertEqual(row["status"], "completed", (row["status_reason"], (attempt / "runner.log").read_text()[-3000:]))
        self.assertIs(row["native"]["success"], True)
        manifest = self.assert_sealed_session(attempt, row, command)
        launcher = json.loads((attempt / "launcher.json").read_text())
        self.assertNotIn("server", launcher)
        self.assertEqual(launcher["host"], "127.0.0.1")
        self.assertIn(launcher["port"], manifest["service"]["session_ports"])
        argv = launcher["client"]["argv"]
        self.assertEqual(argv[argv.index("--host"):], ["--host", "127.0.0.1", "--port", str(launcher["port"])])
        self.assertFalse((attempt / "fake-server-env.json").exists())  # the service holds no attempt's environment

    def test_a_direct_attempt_leases_a_session_of_this_hosts_service_and_starts_no_server(self):
        self.direct_on(None)

    def test_a_direct_attempt_leases_a_session_of_a_pool_service(self):
        self.direct_on("infer-rc365")

    @needs_kernel
    def test_direct_and_review_on_one_pool_service_are_the_exclusive_pair(self):
        """The exclusive matched pair's decisions (keep 3, edit 2, keep 3), each arm on its own session of one pooled
        service: the same counts and the same first divergence as with each attempt's own server."""
        teacher = fx.Teacher([lambda packet: fx.decision(packet, "student", 3),
                              lambda packet: fx.decision(packet, "edit", 2, delta=(0, 0, 0.01)),
                              lambda packet: fx.decision(packet, "student", 3)])
        self.addCleanup(teacher.close)
        review = fx.oeh_config(self.host, self.base / "review.frozen.json", kernel=KERNEL, teacher_url=teacher.url)
        conditions = {"openwam_direct": self.shared(fx.condition(self.host, "openwam_direct"), "infer-rc365"),
                      "openwam_oeh_review": self.shared(fx.condition(self.host, "oeh", policy_config=review),
                                                        "infer-rc365")}
        report, command = self.run_shared(conditions, "infer-rc365", comparisons=PAIR)
        for row in report["attempts"]:
            attempt = self.base / "out/attempts" / row["attempt_id"]
            self.assertEqual((row["status"], row["native"]["success"]), ("completed", True), row["status_reason"])
            self.assert_sealed_session(attempt, row, command)
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_review"]
        self.assertEqual((pair["status"], pair["actual_layout"]), ("matched", scene(0)), pair)
        self.assertEqual((pair["action_counts"], pair["action_parity_first_divergence"]), ([6, 8], 3))
        self.assertEqual(len(teacher.packets()), 3)


if __name__ == "__main__":
    unittest.main()
