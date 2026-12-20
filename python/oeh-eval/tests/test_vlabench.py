"""VLABench campaigns through OpenWAM's pinned `benchmarks/vlabench/single_eval.py`, end to end with fakes.

Each attempt runs for real: `oeh_eval.vlabench_launch` starts the fake OpenWAM server and the VLABench client as
subprocesses; the client runs the vendored pinned single_eval.py, which runs the vendored pinned VLABench Evaluator
(evaluation/evaluator/base.py), `load_env` and the dm_control environment class (envs/), and every condition talks to
the server with the vendored released client over a real WebSocket. Only dm_control and MuJoCo, the scene, the robot,
the model and the envs are fakes (see vlabench_fixture.py). No fixture result is a benchmark result.
"""

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval import campaign as campaign_module
from oeh_eval import runtime_config, vlabench, vlabench_launch
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import NATIVE_VOID, AttemptPlan
from oeh_eval.registry import load_config
from oeh_eval.vlabench_client import NATIVE_SCHEMA, RENDER_MARKER, case_seed, episode_sha256

import vlabench_fixture as fx
from test_shared_serving import L40S, ServiceHost

KERNEL = os.environ.get("OEH_TEST_KERNEL", str(fx.REPOSITORY / "target/debug/oeh"))
HAS_OEH_POLICY = importlib.util.find_spec("oeh_policy") is not None
# What the vendored single_eval.py, the released client and the fakes import; oeh-eval itself needs none of it.
MISSING = [name for name in ("numpy", "yaml", "websockets", "PIL") if importlib.util.find_spec(name) is None]
needs_client_deps = unittest.skipIf(MISSING, f"VLABench client dependencies missing: {MISSING}")
DIRECT, REVIEW = "openwam_direct", "openwam_oeh_review"
# The spec's comparison (examples/matrix/vlabench-review-panel50.yaml).
MATCH = ["seed", "actual_layout", "initial_observation_sha256"]
REQUIRE = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_name",
           "policy.checkpoint_dir", "model.checkpoint_sha256", "model.normalization_sha256",
           "inputs.permitted_observations", "inputs.action_type", "inputs.action_fields", "inputs.action_limits",
           "budgets", "compute"]
PINNED = {"VLABench": vlabench.PINNED_VLABENCH_COMMIT, "OpenWAM": "fa431ecd893ee706883e64fe5fe1464ec8cd928d"}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def lines(name: str) -> list[str]:
    """A vendored pinned file's lines, so a test can say what line N of it reads."""
    return (fx.FIXTURES / name).read_text(encoding="utf-8").splitlines()


class FixtureSourcesTest(unittest.TestCase):
    """The vendored upstream files are the pinned ones, and say what the adapter cites them for."""

    def test_vendored_sources_match_their_manifest(self):
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        self.assertEqual(sorted(manifest), ["OpenWAM", "VLABench"])
        for tree, entry in manifest.items():
            self.assertEqual(entry["commit"], PINNED[tree])
            listed = {name for name in entry["files"]}
            present = {path.relative_to(fx.FIXTURES / tree).as_posix() for path in (fx.FIXTURES / tree).rglob("*")
                       if path.is_file() and "__pycache__" not in path.parts}
            self.assertEqual(present, listed, tree)  # nothing vendored that the manifest does not vouch for
            for name, digest in entry["files"].items():
                self.assertEqual(fx.sha(fx.FIXTURES / tree / name), digest, name)

    def compare_with_checkout(self, tree: str, variable: str):
        root = os.environ.get(variable)
        if not root:
            self.skipTest(f"set {variable} for the byte comparison with the pinned {tree} checkout")
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        if tree == "VLABench":  # the OpenWAM root sits inside an XPolicyLab checkout, whose head moves on
            self.assertEqual(head.strip(), PINNED[tree])
        for name in manifest[tree]["files"]:
            self.assertEqual((Path(root) / name).read_bytes(), (fx.FIXTURES / tree / name).read_bytes(), name)

    def test_vendored_vlabench_matches_the_pinned_checkout(self):
        self.compare_with_checkout("VLABench", "OEH_TEST_VLABENCH_ROOT")

    def test_vendored_openwam_matches_the_pinned_checkout(self):
        self.compare_with_checkout("OpenWAM", "OEH_TEST_OPENWAM_ROOT")

    def test_server_entry_matches_openwams_deploy_server(self):
        """oeh_eval.vlabench_server (libero_openwam) replaces the module-level build_server_from_config, parses the
        argv with the module's own `_build_argparser` and calls `main(argv)`; the fake has the real one's entry
        points and flags, and the campaign passes none of the inference flags (`bash scripts/deploy.sh <ckpt_dir>`)."""
        import ast
        real_source = (fx.FIXTURES / "OpenWAM/openwam/deploy/server.py").read_text()
        tree = ast.parse(real_source)
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([arg.arg for arg in functions["build_server_from_config"].args.args],
                         ["cfg", "ckpt_dir", "device", "ckpt_name"])
        self.assertEqual([arg.arg for arg in functions["main"].args.args], ["argv"])
        deploy = (fx.FIXTURES / "OpenWAM/scripts/deploy.py").read_text()
        self.assertIn("from openwam.deploy.server import main", deploy)
        self.assertIn('exec python "$SCRIPT_DIR/deploy.py" "${ckpt_args[@]}" "$@"',
                      (fx.FIXTURES / "OpenWAM/scripts/deploy.sh").read_text())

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

        real = flags(real_source)
        self.assertEqual(flags(fx.FAKE_SERVER), real)
        self.assertEqual(set(real) - runtime_config.SERVER_PATH_FLAGS, set(vlabench.SERVER_DEFAULTS))
        fake = ast.parse(fx.FAKE_SERVER)
        fake_build = next(node for node in fake.body if isinstance(node, ast.FunctionDef)
                          and node.name == "build_server_from_config")
        self.assertEqual([arg.arg for arg in fake_build.args.args], ["cfg", "ckpt_dir", "device", "ckpt_name"])
        self.assertEqual(vlabench.deploy_device((fx.FIXTURES / "OpenWAM/configs/deploy.yaml").read_text()), "cuda:0")

    def test_the_evaluator_lines_the_adapter_cites(self):
        """VLABench cf588fe evaluation/evaluator/base.py, line by line where the adapter and the docs cite it."""
        base = lines("VLABench/VLABench/evaluation/evaluator/base.py")
        cited = {
            54: 'self.intention_score_threshold = kwargs.get("intention_score_threshold", 0.1)',
            72: "max_episode_length = 200",
            73: "if self.task_configs.get(find_key_by_value(name2config, task), None):",
            78: "agent.reset()",  # outside the per-episode try: a failing reset ends evaluate
            83: "try:",
            88: "info = self.evaluate_single_episode(agent, task, i, self.episode_config[task][i], **kwargs)",
            90: "except Exception as e:",  # the swallowed episode, left out of the metrics
            94: "metric_score = self.compute_metric(task_infos)",
            104: 'with open(os.path.join(self.save_dir, "metrics.json"), "w") as f:',
            107: 'with open(os.path.join(self.save_dir, task, f"detail_info.json"), "w") as f:',
            126: 'env = load_env(task_name, episode_config=episode_config, random_init=False, eval=self.eval_unseen, '
                 'run_mode="eval")',
            129: "env.reset()",
            135: "robot_frame = env.get_robot_frame_position()",
            137: "observation = env.get_observation(require_pcd=False)",
            140: "observation['robot_frame'] = robot_frame",
            147: "pos, euler, gripper_state = agent.predict(observation, **kwargs)",
            149: "quat = euler_to_quaternion(*euler)",
            150: "_, action = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=pos, quat=quat)",
            151: "action = np.concatenate([action, gripper_state])",
            158: "timestep = env.step(action)",
            159: "if timestep.last():",
            168: "i += 1",
            169: "intention_score =  env.get_intention_score(threshold=self.intention_score_threshold)",
            170: "progress_score = env.get_task_progress()",
            173: 'info["consumed_step"] = i',
            177: "env.close()"}
        for number, text in cited.items():
            self.assertEqual(base[number - 1].strip(), text, f"base.py:{number}")
        self.assertEqual(vlabench.EVALUATOR_DEFAULTS["intention_score_threshold"], 0.1)
        envs = lines("VLABench/VLABench/envs/__init__.py")
        self.assertEqual(envs[43].strip(), 'robot_config_overide = default_config.get("robot", {})')
        self.assertEqual(envs[53].strip(), "env.reset()")  # load_env resets once, base.py:129 again
        dm_env = lines("VLABench/VLABench/envs/dm_env.py")
        self.assertEqual(dm_env[117].strip(), "def get_observation(self, require_pcd=True):")
        self.assertEqual(dm_env[149].strip(), "return observation")  # dm_env.py:118-150
        self.assertEqual([line.strip() for line in dm_env[34:40]], [
            "def step(self, action=None):", "if action is None: # robot stay in static",
            "action = self.robot.get_qpos(self.physics)",
            "action = np.concatenate([action, 0.04 * np.ones((2))], axis=-1)", "return super().step(action)",
            "self.timestep += 1"])  # a settle step does not count; a policy step does
        self.assertEqual(lines("VLABench/VLABench/tasks/dm_task.py")[24], "NUM_SUBSTEPS = 100")
        self.assertEqual(lines("VLABench/VLABench/tasks/dm_task.py")[61].strip(),
                         "self.control_timestep = self.physics_timestep * NUM_SUBSTEPS")
        self.assertEqual(lines("VLABench/VLABench/configs/task_config.json")[5].strip(), '"timestep": 1e-3,')
        self.assertEqual(lines("VLABench/VLABench/assets/base/default.xml")[4].strip(), 'timestep="0.001"')
        franka = lines("VLABench/VLABench/robots/single_arm/franka.py")
        self.assertEqual((franka[51].strip(), franka[57].strip()),
                         ("def get_ee_open_state(self, physics=None):", "return True # BUG: should be False"))

    def test_the_openwam_lines_the_adapter_cites(self):
        """XPolicyLab fa431ec benchmarks/vlabench: single_eval.py's loop and prints, single_eval.sh's environment and
        argv, the released client config and the checkpoint's data config."""
        import yaml
        single = lines("OpenWAM/benchmarks/vlabench/single_eval.py")
        cited = {178: "import VLABench.robots  # noqa: F401", 183: "patch_intention_score_keyerror(LM4ManipDMEnv)",
                 185: "tasks, episode_config = _resolve_episodes(cfg, vlabench_root)",
                 194: 'print(f"[vlabench] tasks   : {tasks}")', 195: 'print(f"[vlabench] episodes: {n_episodes}")',
                 202: 'request_timeout=int(cfg.get("request_timeout", 300)),', 233: "evaluator = Evaluator(",
                 237: "max_substeps=1,", 246: "policy.close()", 250: 'out_file = out_dir / "evaluation_result.json"',
                 253: 'print(f"\\n[vlabench] result -> {out_file}")'}
        for number, text in cited.items():
            self.assertEqual(single[number - 1].strip(), text, f"single_eval.py:{number}")
        self.assertEqual(vlabench.LOG_TASKS.findall("[vlabench] tasks   : ['select_toy']\n"), ["['select_toy']"])
        script = (fx.FIXTURES / "OpenWAM/benchmarks/vlabench/single_eval.sh").read_text()
        for export in ('export PYTHONPATH="${VLABENCH_PATH}:${SCRIPT_DIR}:${PYTHONPATH:-}"',
                       'export VLABENCH_ROOT="${VLABENCH_ROOT:-${VLABENCH_PATH}/VLABench}"',
                       'export MUJOCO_GL="${MUJOCO_GL:-egl}"', 'export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"',
                       'export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"'):
            self.assertIn(export, script)
        self.assertEqual(re.findall(r"(--[a-z-]+) ", script.split('single_eval.py" \\', 1)[1]),
                         ["--config", "--eval-track", "--n-episodes", "--save-dir", "--host", "--port"])
        self.assertIn('task_args=(--tasks "${task}")', script)  # between --eval-track and --n-episodes
        client = yaml.safe_load((fx.FIXTURES / "OpenWAM/benchmarks/vlabench/policy_config.yml").read_text())
        self.assertEqual({key: client[key] for key in ("request_timeout", "head_camera_index",
                                                       "left_wrist_camera_index", "right_wrist_camera_index",
                                                       "n_episodes", "visualization")},
                         {"request_timeout": 300, "head_camera_index": 2, "left_wrist_camera_index": 3,
                          "right_wrist_camera_index": 0, "n_episodes": 50, "visualization": False})
        data = lines("OpenWAM/configs/dataloader/vlabench.yaml")
        self.assertEqual((data[34], data[41]), ('unify_action_map: ["0-9"]', "num_frames: 33"))
        if HAS_OEH_POLICY:
            from oeh_policy.vlabench import CAMERAS, CLIENT_SETTINGS
            self.assertEqual({key: client[key] for key in CLIENT_SETTINGS}, CLIENT_SETTINGS)
            self.assertEqual(CAMERAS, (("forward", 2), ("wrist", 3), ("right", 0)))


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base / "host")
        patcher = patch.object(vlabench, "PINNED_VLABENCH_COMMIT", self.host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)

    def config(self, name="campaign.json", conditions=None, **kwargs):
        return fx.campaign(self.host, conditions or {DIRECT: fx.condition(self.host, DIRECT)}, self.base / name,
                           **kwargs)

    def test_a_campaign_binds_one_frozen_track_episode(self):
        config = load_config(self.config())
        self.assertEqual((config.task, config.seeds, config.panel.case_id), (fx.TASK, (fx.EPISODE,), fx.CASE))
        frozen = config.freeze_shared()
        self.assertEqual(frozen["native_step_limit"], 200)  # the Evaluator's default: select_toy's series sets none
        self.assertEqual(frozen["source_git_head"], self.host.commit)
        scenario = config.scenario(fx.EPISODE, DIRECT)
        self.assertEqual(scenario.reset["case_seed"], case_seed(fx.TRACK, fx.TASK, fx.EPISODE))
        self.assertNotEqual(case_seed(fx.TRACK, fx.TASK, 0), case_seed(fx.TRACK, fx.TASK, 1))
        for key, value, message in (
                ("track", "track_5_unseen_task", "track must be one of"),
                ("task_name", "select toy", "task_name must be a task name"),
                ("n_episodes", 2, "one native episode per attempt"),
                ("episode", 3, "must index the track's episodes"),
                ("track_sha256", "x", "track_sha256 must be a sha256"),
                ("native_step_limit", 100, "native_step_limit differs from the frozen panel case"),
                ("client_prefix", "nice", "client_prefix must be a list"),
                ("seeds", [0], "seeds must be exactly"),
                ("split", "test", "split must be development or sealed"),
                ("task_panel", None, "bind one frozen task panel case")):
            with self.subTest(key=key):
                data = json.loads(self.config().read_text())
                if key in ("seeds", "split"):
                    data[key] = value
                elif key == "task_panel":
                    del data["task_panel"]
                else:
                    data["benchmark_settings"][key] = value
                (self.base / f"{key}.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.base / f"{key}.json")

    def test_only_the_unmodified_pin_with_the_panels_track_files_runs(self):
        path = self.config()
        with patch.object(vlabench, "PINNED_VLABENCH_COMMIT", vlabench.PINNED_VLABENCH_COMMIT[::-1]):
            with self.assertRaisesRegex(ValueError, "unmodified pin"):
                load_config(path)
        for label, edit, message in (
                ("limit", lambda case: case.update(native_step_limit=100),
                 "native step limit 100 differs from the pinned step limit 200"),
                ("track", lambda case: case.update(track_sha256="0" * 64), "differs from the one the panel was drawn"),
                ("count", lambda case: case.update(track_episodes=4), "lists 3 episodes of select_toy, the panel 4"),
                ("episode", lambda case: case.update(episode_config_sha256="0" * 64),
                 "the track episode's config differs from the frozen one")):
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.config(f"{label}.json", panel_edit=edit)).freeze_shared()
        assets = json.loads(path.read_text())["assets"]
        self.host.assets.write_text("[]")
        with self.assertRaisesRegex(ValueError, "VLABench asset changed"):
            load_config(path).freeze_shared()
        self.host.assets.write_text(json.dumps([{"root": str(self.host.package / "assets"), "files": 1,
                                                 "tree_sha256": "fixture"}]))
        self.assertEqual(fx.sha(self.host.assets), next(iter(assets.values())))
        (self.host.package / "envs/dm_env.py").write_text("# locally patched\n")
        with self.assertRaisesRegex(ValueError, "tracked modifications"):
            load_config(path).freeze_shared()

    def test_randomness_no_seed_reaches_is_refused(self):
        host = fx.build(self.base / "pos-host", randomness={"pos": True})
        with patch.object(vlabench, "PINNED_VLABENCH_COMMIT", host.commit):
            path = fx.campaign(host, {DIRECT: fx.condition(host, DIRECT)}, self.base / "pos.json")
            with self.assertRaisesRegex(ValueError, r"randomness \['pos'\] that no seed of OEH's reaches"):
                load_config(path).freeze_shared()

    def test_the_frozen_oeh_config_must_name_this_campaign(self):
        policy_config, kernel = self.base / "oeh.json", self.base / "oeh-kernel"
        kernel.write_text("fixture kernel\n")
        accounts = self.base / "codex-accounts.txt"
        weights = self.host.checkpoint / fx.WEIGHTS
        data = {
            "schema": "oeh.policy.v1", "benchmark": "vlabench", "mode": "review", "embodiment": "single_arm_eef",
            "native_step_limit": 200, "max_chunk_steps": 32, "kernel": str(kernel), "output": str(self.base / "rt"),
            "checkpoint_sha256": fx.sha(weights),
            "normalization_sha256": fx.sha(self.host.checkpoint / "normalization_stats.npy"),
            "review": {"teacher": {"model": "teacher-x", "codex_accounts_file": str(accounts)}},
            "vlabench": {"root": str(self.host.vlabench), "openwam_root": str(self.host.openwam),
                         "official_client_path": str(self.host.client_dir / "openwam2vlabench_interface.py"),
                         "single_eval_path": str(self.host.client_dir / "single_eval.py"),
                         "checkpoint_file": str(weights),
                         "normalization_file": str(self.host.checkpoint / "normalization_stats.npy"),
                         "track": fx.TRACK, "task_name": "select_fruit", "episode": fx.EPISODE}}
        policy_config.write_text(json.dumps(data))
        condition = fx.condition(self.host, "oeh", policy_config=policy_config)
        del condition["configuration"]["configuration_ref"]  # this test rewrites the file under one campaign
        condition["model"]["teacher_model_id"] = "teacher-x"
        config = load_config(self.config("oeh-campaign.json", {REVIEW: condition}))
        plan = AttemptPlan(f"oeheval-{fx.TASK}-{fx.EPISODE}-{REVIEW}", "development",
                           config.scenario(fx.EPISODE, REVIEW), config.conditions[REVIEW], self.base / "attempt")

        def issues():
            return config.make_scenario().preflight(plan)
        self.assertEqual(issues(), [
            "OEH embodiment profile must be single_arm_ee for VLABench",
            f"the review teacher's credential file {str(accounts)!r} does not exist on this host",
            "OEH policy config vlabench.task_name differs from the campaign",
            "OEH policy config does not pin oeh_policy/vlabench_entry.py in identity_files"])
        accounts.write_text("/fixture/codex-login\n")
        data.update(embodiment="single_arm_ee",
                    identity_files={"/workspace/oeh/python/oeh-policy/oeh_policy/vlabench_entry.py": "0" * 64})
        data["vlabench"]["task_name"] = fx.TASK
        policy_config.write_text(json.dumps(data))
        self.assertEqual(issues(), [])
        for output in ("rt", "~/rt"):  # the runtime would resolve it in the client's working directory
            policy_config.write_text(json.dumps({**data, "output": output}))
            self.assertEqual(issues(), ["OEH policy config output must be an absolute path"])
        policy_config.write_text(json.dumps({**data, "mode": "fast"}))
        self.assertEqual(issues(), ["OEH policy config mode 'fast'; VLABench runs OEH review mode only"])
        with patch("oeh_eval.vlabench.reviewable", lambda: ("robodojo",)):  # the registry gates the mode
            policy_config.write_text(json.dumps(data))
            self.assertEqual(issues(), ["OEH policy config mode 'review'; VLABench runs OEH review mode only"])
        policy_config.write_text(json.dumps({**data, "native_step_limit": 300}))
        self.assertEqual(issues(), ["OEH policy config step limit differs from the campaign"])
        policy_config.write_text(json.dumps(data))
        plan.condition.model["teacher_model_id"] = "teacher-y"
        self.assertEqual(issues(), ["model.teacher_model_id 'teacher-y' must name the frozen review teacher's model "
                                    "'teacher-x'"])
        plan.condition.model["teacher_model_id"] = "teacher-x"
        plan.condition.model["gpt_model_id"] = "a-brain"
        self.assertEqual(issues(), ["VLABench runs OEH review mode only: no condition has a slow brain "
                                    "(model.gpt_model_id)"])
        direct = AttemptPlan("x", "development", config.scenario(fx.EPISODE, REVIEW),
                             load_config(self.config()).conditions[DIRECT], self.base / "direct")
        direct.condition.model["teacher_model_id"] = "teacher-x"
        self.assertIn("only the review OEH condition has a teacher: model.teacher_model_id must be absent",
                      config.make_scenario().preflight(direct))

    def test_preflight_checks_the_client_contract_and_the_frozen_compute(self):
        condition = fx.condition(self.host, DIRECT)
        condition["budgets"]["max_chunk_steps"] = 4
        condition["inputs"]["action_fields"] = ["target_pos", "target_euler"]
        condition["compute"]["driver_version"] = "FILL_FROM_POD"
        config = load_config(self.config("bad.json", {DIRECT: condition}))
        plan = AttemptPlan("x", "development", config.scenario(fx.EPISODE, DIRECT), config.conditions[DIRECT],
                           self.base / "attempt")
        self.assertEqual(config.make_scenario().preflight(plan), [
            "action fields must be the released client's predict return ['target_pos', 'target_euler', "
            "'gripper_state']",
            "VLABench's Evaluator takes one target per predict: max_chunk_steps must be 1",
            "compute device, driver, simulator and environment identities must be frozen"])


class JudgeTest(unittest.TestCase):
    """The evaluator-side record decides, cross-checked against the Evaluator's and single_eval's own files."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base / "host")
        with patch.object(vlabench, "PINNED_VLABENCH_COMMIT", self.host.commit):
            self.config = load_config(fx.campaign(self.host, {DIRECT: fx.condition(self.host, DIRECT)},
                                                  self.base / "campaign.json"))
        self.plan = AttemptPlan(f"oeheval-{fx.TASK}-{fx.EPISODE}-{DIRECT}", "development",
                                self.config.scenario(fx.EPISODE, DIRECT), self.config.conditions[DIRECT],
                                self.base / "attempt")
        self.plan.output.mkdir()
        self.run = self.plan.attempt_id + ".r0123abcd"
        self.config.runs[self.plan.attempt_id] = self.run  # what launch() records for the judge

    def files(self):
        return self.config.make_scenario().native_files(self.plan, self.run)

    def write(self, *, success=True, steps=3, consumed=None, intention=1.0, progress=1.0, outcome="completed",
              failure=None, detail=None, metrics=None, result=None, log=None, **native):
        consumed = (steps - 1 if success else steps) if consumed is None else consumed
        nan = float("nan")
        recorded = nan if intention is None else intention
        data = {"schema": NATIVE_SCHEMA, "track": fx.TRACK, "task": fx.TASK, "episode": fx.EPISODE, "episode_id": 0,
                "episode_config_sha256": self.config.benchmark_settings["episode_config_sha256"],
                "track_episodes": fx.EPISODES, "case_seed": case_seed(fx.TRACK, fx.TASK, fx.EPISODE),
                "step_limit": 200, "native_steps": steps, "settle_steps": 20, "predict_calls": steps,
                "ik_calls": steps, "ik_failures": 0, "load_env_calls": 1, "agent_resets": 1,
                "intention_score": intention, "intention_score_unavailable": intention is None,
                "progress_score": progress, "initial_scene_sha256": "f" * 64, "evidence_mismatches": [],
                "policy_module": "openwam2vlabench_interface", "cwd": str(self.host.openwam), "outcome": outcome,
                "success": success, "consumed_step": consumed, "info_task": fx.TASK, **native}
        if failure is not None:
            data["failure"] = failure
            for key in ("success", "consumed_step", "info_task"):
                data.pop(key)
        (self.plan.output / "native-episode.json").write_text(json.dumps(data))
        files = self.files()
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        if detail is None:
            detail = [] if outcome == "void" else [{"task": fx.TASK, "success": success, "consumed_step": consumed,
                                                    "intention_score": recorded, "progress_score": progress}]
        files["native_detail_info"].write_text(json.dumps(detail))
        task_metrics = {"success_rate": float(success), "intention_score": recorded, "progress_score": progress}
        files["native_metrics"].write_text(json.dumps(metrics if metrics is not None else {fx.TASK: task_metrics}))
        files["native_evaluation_result"].write_text(json.dumps(
            result if result is not None else {fx.TASK: {**task_metrics, "n_episodes": 1}}))
        (self.plan.output / "runner.log").write_text(log if log is not None else (
            f"[vlabench] tasks   : ['{fx.TASK}']\n[vlabench] episodes: 1\n\n"
            f"[vlabench] result -> {files['native_evaluation_result']}\n"))
        return files["native_detail_info"]

    def judge(self, result):
        return self.config.make_judge().read_native(self.plan, result)

    def test_success_is_the_evaluators_and_the_score_its_progress(self):
        outcome = self.judge(self.write())
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score), (True, 1.0))
        self.assertEqual(outcome.actual_layout, f"{fx.TRACK}/{fx.TASK}/{fx.EPISODE}@{'f' * 64}")
        self.assertEqual(outcome.evidence_path, self.plan.output / "native-episode.json")

    def test_a_failure_runs_every_step_of_the_limit(self):
        outcome = self.judge(self.write(success=False, steps=200, progress=0.25))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.score), (False, 0.25))

    def test_the_intention_keyerror_patch_leaves_the_episode_judged(self):
        """single_eval.py's patch_intention_score_keyerror returns NaN: the official files write NaN, the record
        none and says the score is unavailable; success and progress stand."""
        outcome = self.judge(self.write(intention=None))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertIs(outcome.success, True)
        self.assertIn("NaN", self.files()["native_metrics"].read_text())

    def test_a_simulator_failure_the_evaluator_swallowed_voids_the_episode(self):
        for stage, error in (("env_step", "PhysicsError"), ("load_env", "ValueError"), ("env_reset", "RuntimeError"),
                             ("native_metrics", "KeyError"), ("env_close", "RuntimeError")):
            with self.subTest(stage):
                outcome = self.judge(self.write(outcome="void", failure={"stage": stage, "error": error,
                                                                          "message": "fixture"}))
                self.assertFalse(outcome.valid)
                self.assertTrue(outcome.reason.startswith(NATIVE_VOID), outcome.reason)
                self.assertIn(f"after {error} in {stage}", outcome.reason)

    def test_what_does_not_void_an_episode_is_unjudged(self):
        cases = {"a failure in env_step (ValueError) does not void": dict(
                     outcome="void", failure={"stage": "env_step", "error": "ValueError", "message": "x"}),
                 "a failure in predict (RuntimeError) does not void": dict(
                     outcome="void", failure={"stage": "predict", "error": "RuntimeError", "message": "x"}),
                 "lists an episode the record says it voided": dict(
                     outcome="void", failure={"stage": "env_step", "error": "PhysicsError", "message": "x"},
                     detail=[{"task": fx.TASK}]),
                 "native VLABench episode failed in predict: TimeoutError: no answer": dict(
                     outcome="error", failure={"stage": "predict", "error": "TimeoutError", "message": "no answer"})}
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                outcome = self.judge(self.write(**kwargs))
                self.assertFalse(outcome.valid)
                self.assertFalse(outcome.reason.startswith(NATIVE_VOID))
                self.assertIn(reason, outcome.reason)

    def test_inconsistent_or_foreign_evidence_is_unjudged(self):
        other = self.files()["native_evaluation_result"].with_name("other.json")
        cases = {"case_seed": dict(case_seed=1), "episode_id": dict(episode_id=1), "agent_resets": dict(agent_resets=2),
                 "native episode cwd": dict(cwd=str(self.host.vlabench)),
                 "another step limit or built more than one scene": dict(load_env_calls=2),
                 "inconsistent with the step limit and outcome": dict(consumed=3),
                 "a failure runs": None,
                 "exactly one predict and one IK solve": dict(predict_calls=4),
                 "info names another task": dict(info_task="select_fruit"),
                 "progress score must be a finite number": dict(progress=float("inf")),
                 "detail_info.json disagrees": dict(detail=[{"task": fx.TASK, "success": False, "consumed_step": 2,
                                                             "intention_score": 1.0, "progress_score": 1.0}]),
                 "exactly the one episode": dict(detail=[]),
                 "metrics.json disagrees": dict(metrics={fx.TASK: {"success_rate": 0.0}}),
                 "metrics.json must hold exactly": dict(metrics={fx.TASK: {"success_rate": 1.0}, "select_fruit": {}}),
                 "evaluation_result.json disagrees": dict(result={fx.TASK: {"success_rate": 1.0, "n_episodes": 2}}),
                 "resolving the one task": dict(log="[vlabench] tasks   : ['select_toy', 'select_fruit']\n"),
                 "names another evaluation_result.json": dict(
                     log=f"[vlabench] tasks   : ['{fx.TASK}']\n[vlabench] episodes: 1\n[vlabench] result -> {other}\n")}
        cases["a failure runs"] = dict(success=False, steps=5)
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                outcome = self.judge(self.write(**kwargs))
                self.assertFalse(outcome.valid, reason)
                self.assertIn("native VLABench result invalid", outcome.reason)
                expected = "inconsistent with the step limit" if reason == "a failure runs" else reason
                self.assertIn(expected, outcome.reason)
        (self.plan.output / "native-episode.json").unlink()
        self.assertIn("native-episode.json", self.judge(None).reason)

    def test_an_attempt_this_process_never_launched_is_unjudged(self):
        result = self.write()
        del self.config.runs[self.plan.attempt_id]
        outcome = self.judge(result)
        self.assertFalse(outcome.valid)
        self.assertIn(f"no execution of {self.plan.attempt_id} was launched", outcome.reason)


@needs_client_deps
class LauncherTest(unittest.TestCase):
    def test_client_environment_mirrors_single_eval_sh(self):
        spec = {"client": {"pythonpath": ["/VLABench", "/OpenWAM/benchmarks/vlabench"],
                           "environment": {"VLABENCH_ROOT": "/VLABench/VLABench", "MUJOCO_GL": "egl"},
                           "unset": ["OEH_POLICY_CONFIG"]}}
        env = vlabench_launch.client_environment(spec, {"PYTHONPATH": "/extra", "OEH_POLICY_CONFIG": "/x.json",
                                                        "TMPDIR": "/scratch"})
        self.assertEqual(env["PYTHONPATH"], "/VLABench:/OpenWAM/benchmarks/vlabench:/extra")
        self.assertEqual((env["VLABENCH_ROOT"], env["MPLCONFIGDIR"]), ("/VLABench/VLABench", "/scratch/matplotlib"))
        self.assertNotIn("OEH_POLICY_CONFIG", env)
        argv = vlabench_launch.client_argv({"client": {"prefix": ["nice"], "python": "/envs/vlabench/bin/python",
                                                       "module": "oeh_eval.vlabench_client",
                                                       "arguments": ["--port", "{port}"]}}, 50123)
        self.assertEqual(argv, ["nice", "/envs/vlabench/bin/python", "-m", "oeh_eval.vlabench_client", "--port",
                                "50123"])

    def test_the_launch_is_single_eval_sh_for_one_task_and_one_episode(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            host = fx.build(base / "host")
            with patch.object(vlabench, "PINNED_VLABENCH_COMMIT", host.commit):
                config = load_config(fx.campaign(host, {DIRECT: fx.condition(host, DIRECT)}, base / "c.json"))
                config.freeze_shared()
                plan = AttemptPlan(f"oeheval-{fx.TASK}-{fx.EPISODE}-{DIRECT}", "development",
                                   config.scenario(fx.EPISODE, DIRECT), config.conditions[DIRECT], base / "attempt")
                plan.output.mkdir()
                launch = config.make_scenario().launch(plan, plan.attempt_id + ".r1", base / "sidecar.jsonl")
            spec = json.loads((plan.output / "vlabench-launch.json").read_text())
            client = spec["client"]
            save = plan.output.resolve() / "vlabench-eval" / (plan.attempt_id + ".r1")
            self.assertEqual(client["arguments"], [
                "--config", str(host.client_dir / "policy_config.yml"), "--eval-track", fx.TRACK, "--tasks", fx.TASK,
                "--n-episodes", "1", "--save-dir", str(save), "--host", "127.0.0.1", "--port", "{port}"])
            self.assertEqual(client["pythonpath"], [str(host.vlabench), str(host.client_dir)])
            environment = client["environment"]
            self.assertEqual({key: environment[key] for key in ("VLABENCH_ROOT", "MUJOCO_GL", "PYOPENGL_PLATFORM",
                                                                "MUJOCO_EGL_DEVICE_ID", "PYTHONHASHSEED")},
                             {"VLABENCH_ROOT": str(host.package), "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                              "MUJOCO_EGL_DEVICE_ID": "0", "PYTHONHASHSEED": "0"})
            self.assertEqual(json.loads(environment["OEH_EVAL_VLABENCH_CASE"]),
                             {"track": fx.TRACK, "task": fx.TASK, "episode": fx.EPISODE})
            self.assertEqual(spec["server"]["argv"][-8:], ["--ckpt-dir", str(host.checkpoint), "--ckpt-name",
                                                           fx.WEIGHTS, "--host", "127.0.0.1", "--port", "{port}"])
            self.assertIn(runtime_config.EXPECTED_ENV, spec["server"]["unset"])
            self.assertEqual(launch.command[1:3], ("-m", "oeh_eval.vlabench_launch"))


@needs_client_deps
class VLABenchCampaignTest(unittest.TestCase):
    """Real launcher, server entry, released client, single_eval.py and Evaluator; fake simulator and model."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def host(self, name="host", **kwargs):
        host = fx.build(self.base / name, **kwargs)
        patcher = patch.object(vlabench, "PINNED_VLABENCH_COMMIT", host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)
        return host

    def run_campaign(self, host, conditions, name="out", **kwargs):
        path = fx.campaign(host, conditions, self.base / f"{name}.json", **kwargs)
        return run_campaign(load_config(path), self.base / name), self.base / name

    def direct(self, host, name="out", **kwargs):
        report, root = self.run_campaign(host, {DIRECT: fx.condition(host, DIRECT)}, name, **kwargs)
        row = report["attempts"][0]
        return row, root / "attempts" / row["attempt_id"]

    def test_the_direct_condition_runs_the_pinned_evaluator_and_is_judged_from_its_record(self):
        host = self.host()
        row, attempt = self.direct(host)
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual((row["native"]["success"], row["native"]["score"]), (True, 1.0))
        self.assertRegex(row["native"]["actual_layout"], rf"^{fx.TRACK}/{fx.TASK}/{fx.EPISODE}@[0-9a-f]{{64}}$")
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual({key: native[key] for key in ("outcome", "success", "native_steps", "consumed_step",
                                                       "settle_steps", "predict_calls", "ik_calls", "ik_failures",
                                                       "load_env_calls", "agent_resets", "step_limit")},
                         {"outcome": "completed", "success": True, "native_steps": 3, "consumed_step": 2,
                          "settle_steps": 2 * 10, "predict_calls": 3, "ik_calls": 3, "ik_failures": 0,
                          "load_env_calls": 1, "agent_resets": 1, "step_limit": 200})
        self.assertEqual((native["policy_module"], native["case_seed"]),
                         ("openwam2vlabench_interface", case_seed(fx.TRACK, fx.TASK, fx.EPISODE)))
        episodes = json.loads((host.package / f"configs/evaluation/tracks/{fx.TRACK}.json").read_text())[fx.TASK]
        self.assertEqual(native["episode_config_sha256"], episode_sha256(episodes[fx.EPISODE]))
        # The official files of this execution, under its run id, attached as evidence.
        run_dir = attempt / "vlabench-eval" / row["run_id"] / fx.TRACK
        self.assertEqual(json.loads((attempt / "evidence/native_detail_info").read_text()),
                         [{"task": fx.TASK, "success": True, "consumed_step": 2, "intention_score": 1.0,
                           "progress_score": 1.0}])
        self.assertEqual((run_dir / fx.TASK / "detail_info.json").read_bytes(),
                         (attempt / "evidence/native_detail_info").read_bytes())
        self.assertEqual(json.loads((attempt / "evidence/native_evaluation_result").read_text()),
                         {fx.TASK: {"success_rate": 1.0, "intention_score": 1.0, "progress_score": 1.0,
                                    "n_episodes": 1}})
        events = rows(attempt / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        for kind, count in (("observation", 3), ("action_proposed", 3), ("native_step_completed", 3),
                            ("initial_layout", 1)):
            self.assertEqual(kinds.count(kind), count, kind)
        self.assertNotIn("action_executed", kinds)  # no OEH receipt exists in condition 1
        observation = next(e["payload"] for e in events if e["kind"] == "observation")
        self.assertEqual(observation["fields"], ["instruction", "state", "vision"])
        self.assertEqual(set(observation["descriptor"]["vision"]), {"forward", "wrist", "right"})
        self.assertEqual(set(observation["descriptor"]["state"]), {"ee_state", "finger_qpos", "robot_frame"})
        self.assertNotIn("policy_input_sha256", observation)
        proposed = [e["payload"]["action"] for e in events if e["kind"] == "action_proposed"]
        # The released client's conversion: base-frame EEF10 back to world (+ robot base), rot6d -> extrinsic xyz
        # Euler, the gripper slot thresholded at 0.5 to both fingers 0.04 (open) or 0.
        self.assertEqual([round(action[0] - proposed[0][0], 6) for action in proposed], [0.0, 0.01, 0.02])
        self.assertEqual([action[6:] for action in proposed], [[0.04, 0.04], [0.0, 0.0], [0.04, 0.04]])
        self.assertAlmostEqual(proposed[0][3], math.pi, places=5)
        completed = [e["payload"] for e in events if e["kind"] == "native_step_completed"]
        self.assertEqual([(e["native_steps_before"], e["native_steps_after"], e["last"]) for e in completed],
                         [(0, 1, False), (1, 2, False), (2, 3, True)])
        self.assertEqual([e["sha256"] for e in completed],
                         [e["payload"]["sha256"] for e in events if e["kind"] == "action_proposed"])
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual(env["differences"], [])
        effective = env["effective"]
        self.assertEqual(effective["evaluator"], {"tasks": [fx.TASK], "n_episodes": 1, "max_substeps": 1,
                                                  "tolerance": 0.01, "metrics": ["success_rate", "intention_score",
                                                                                 "progress_score"],
                                                  "intention_score_threshold": 0.1, "eval_unseen": False,
                                                  "unnorm_key": "primitive", "visualization": False})
        self.assertEqual((effective["step_limit"], effective["agent"]), (200, {"name": "openwam", "control_mode": "ee"}))
        self.assertEqual(effective["client"]["tasks"], [fx.TASK])
        self.assertEqual(effective["policy_module"]["name"], "openwam2vlabench_interface")
        self.assertEqual(effective["environment"], {"VLABENCH_ROOT": str(host.package), "MUJOCO_GL": "egl",
                                                    "PYOPENGL_PLATFORM": "egl", "PYTHONHASHSEED": "0"})
        client_python = os.environ.get("OEH_TEST_VLABENCH_PYTHON")
        if client_python:  # the client really ran under that interpreter (the VLABench env's is 3.10)
            version = subprocess.check_output([client_python, "-c", "import sys; print(sys.version.split()[0])"],
                                              text=True).strip()
            self.assertEqual(effective["python_version"], version)
        server = json.loads((attempt / "evidence/runtime_config_policy").read_text())
        self.assertEqual((server["entry"], server["differences"]), ("openwam_server", []))
        built = server["constructor_args"]
        self.assertEqual((built["ckpt_name"], built["device"]), (fx.WEIGHTS, "cuda:0"))
        self.assertEqual(built["server_args"], vlabench.SERVER_DEFAULTS)  # deploy.sh's: no inference flag
        launcher = json.loads((attempt / "evidence/launcher_report").read_text())
        self.assertEqual((launcher["status"], launcher["client"]["returncode"]), (0, 0))
        wire = [message["type"] for message in rows(attempt / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset", "obs", "obs", "obs"])  # nothing carries success
        log = (attempt / "evidence/runner_log").read_text()
        self.assertIn(f"[vlabench] tasks   : ['{fx.TASK}']", log)
        self.assertNotIn("Failed to converge", log)

    def test_the_case_seed_fixes_the_scene_and_another_case_draws_another(self):
        host = self.host()
        first, first_attempt = self.direct(host, "first")
        again, again_attempt = self.direct(host, "again")
        other, _ = self.direct(host, "other", case=host.case(episode=2))
        for row in (first, again, other):
            self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual(first["native"]["actual_layout"], again["native"]["actual_layout"])
        self.assertEqual(first["initial_observation_sha256"], again["initial_observation_sha256"])
        self.assertNotEqual(first["native"]["actual_layout"].split("@")[1], other["native"]["actual_layout"].split("@")[1])
        textures = []
        for attempt in (first_attempt, again_attempt):
            scene = next(e["payload"] for e in rows(attempt / "evidence/policy_events") if e["kind"] == "initial_layout")
            textures.append((scene["scene_sha256"], scene["episode_config_sha256"]))
        self.assertEqual(textures[0], textures[1])

    def test_a_physics_error_in_a_step_voids_the_episode_for_every_arm(self):
        host = self.host(physics_error_at=1)  # the second policy step raises mjWARN_BADQACC
        row, attempt = self.direct(host)
        self.assertEqual((row["status"], row["failure_class"]), ("unjudged", "benchmark_void"))
        self.assertTrue(row["status_reason"].startswith(NATIVE_VOID), row["status_reason"])
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["outcome"], native["failure"]["stage"], native["failure"]["error"]),
                         ("void", "env_step", "PhysicsError"))
        self.assertIn("mjWARN_BADQACC", native["failure"]["message"])
        # The Evaluator swallowed it (base.py:90-92) and left the episode out of its files; single_eval exited 0.
        self.assertEqual(json.loads((attempt / "evidence/native_detail_info").read_text()), [])
        self.assertEqual(json.loads((attempt / "evidence/launcher_report").read_text())["client"]["returncode"], 0)
        self.assertIn("mjWARN_BADQACC", (attempt / "evidence/runner_log").read_text())

    def test_a_renderer_failure_is_the_devices_not_the_arms(self):
        host = self.host(render_fail_at=1)
        row, attempt = self.direct(host)
        self.assertEqual((row["status"], row["failure_class"]), ("aborted", "infrastructure"))
        self.assertIn("the simulator reported a GPU crash", row["status_reason"])
        self.assertIn(RENDER_MARKER, row["status_reason"])
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["outcome"], native["failure"]["stage"]), ("error", "observation"))
        self.assertIn(f"{RENDER_MARKER}: RuntimeError: fixture EGL error", (attempt / "evidence/runner_log").read_text())

    def test_the_step_limit_ends_a_failed_episode(self):
        host = self.host(success_after=None, step_limit=5)
        row, attempt = self.direct(host)
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual((row["native"]["success"], row["native"]["score"]), (False, 0.25))
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["step_limit"], native["native_steps"], native["consumed_step"]), (5, 5, 5))
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["effective"]["step_limit"], env["differences"]), (5, []))

    def test_inverse_kinematics_that_does_not_converge_is_counted_and_the_loop_steps_on(self):
        host = self.host(reach=0.0)
        row, attempt = self.direct(host)
        self.assertEqual(row["status"], "completed", row["status_reason"])
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["ik_calls"], native["ik_failures"], native["native_steps"]), (3, 3, 3))
        completed = [e["payload"] for e in rows(attempt / "evidence/policy_events") if e["kind"] == "native_step_completed"]
        self.assertEqual([e["ik_success"] for e in completed], [False, False, False])
        self.assertEqual((attempt / "evidence/runner_log").read_text().count("Failed to converge after 99 steps"), 3)

    def test_the_intention_keyerror_patch_keeps_the_episode(self):
        host = self.host(intention_keyerror=True)
        row, attempt = self.direct(host)
        self.assertEqual(row["status"], "completed", row["status_reason"])
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["intention_score"], native["intention_score_unavailable"]), (None, True))
        self.assertTrue(math.isnan(json.loads((attempt / "evidence/native_metrics").read_text())[fx.TASK]
                                   ["intention_score"]))
        self.assertIn("reporting intention_score=nan", (attempt / "evidence/runner_log").read_text())

    def test_a_runtime_config_mismatch_refuses_before_the_policy_runs(self):
        host = self.host()
        original = vlabench.VLABenchScenario.expected_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "step_limit": 7}

        with patch.object(vlabench.VLABenchScenario, "expected_runtime", drifted):
            row, attempt = self.direct(host)
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("step_limit: ran 200, frozen 7", row["status_reason"])
        kinds = [event["kind"] for event in rows(attempt / "evidence/policy_events")]
        self.assertNotIn("observation", kinds)
        self.assertNotIn("obs", [message["type"] for message in rows(attempt / "fake-server-wire.jsonl")])

    def test_a_server_config_mismatch_refuses_before_loading_weights(self):
        host = self.host()
        original = vlabench.VLABenchScenario.expected_policy_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "device": "cuda:1"}

        with patch.object(vlabench.VLABenchScenario, "expected_policy_runtime", drifted):
            row, attempt = self.direct(host)
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("device: ran 'cuda:0', frozen 'cuda:1'", row["status_reason"])
        self.assertFalse((attempt / "fake-server-wire.jsonl").exists())  # no server answered
        self.assertIn("effective OpenWAM server config differs", (attempt / "evidence/policy_server_log").read_text())

    def test_leftovers_named_after_the_same_execution_refuse_it(self):
        """An OEH runtime directory already named after this execution (VLABENCH_RUN_ID) refuses it before launch.
        The native result root is checked too; it lies inside the attempt directory, which the campaign always
        creates new, so only a direct call can show that check."""
        if not HAS_OEH_POLICY:
            self.skipTest("freezing the OEH condition needs oeh_policy")
        host = self.host()
        attempt_id = f"oeheval-{fx.TASK}-{fx.EPISODE}-{REVIEW}"
        run = attempt_id + ".r0badc0de"
        config = load_config(fx.campaign(host, {DIRECT: fx.condition(host, DIRECT)}, self.base / "unit.json"))
        plan = AttemptPlan(attempt_id, "development", config.scenario(fx.EPISODE, DIRECT), config.conditions[DIRECT],
                           self.base / "unit")
        self.assertEqual(config.make_scenario().run_leftovers(plan, run), [])
        vlabench.result_root(plan, run).mkdir(parents=True)
        self.assertEqual(config.make_scenario().run_leftovers(plan, run), [vlabench.result_root(plan, run)])
        kernel, key = self.base / "oeh-kernel", self.base / "secrets/openai.env"
        kernel.write_text("fixture kernel\n")
        key.parent.mkdir()
        key.write_text("OPENAI_API_KEY=fixture\n")
        frozen = fx.oeh_config(host, self.base / "review.frozen.json", kernel=str(kernel),
                               teacher_url="http://127.0.0.1:9/v1", key_file=key)
        output = (self.base / "out/attempts" / attempt_id).resolve()
        runtime = ((self.base / "review.frozen-runtime").resolve() /
                   f"{run}-{hashlib.sha256(str(output).encode()).hexdigest()[:12]}")
        runtime.mkdir(parents=True)
        with patch.object(campaign_module, "_execution_id", lambda attempt: run):
            report, root = self.run_campaign(host, {REVIEW: fx.condition(host, "oeh", policy_config=frozen)})
        row = report["attempts"][0]
        self.assertEqual((row["status"], row["status_reason"]),
                         ("preflight_failed", f"native output for execution {run} already exists: {runtime}"))
        self.assertFalse((root / "attempts" / attempt_id / "vlabench-launch.json").exists())  # nothing launched

    def test_direct_and_oeh_review_are_one_matched_pair(self):
        """Condition 2 is condition 1's launch with the frozen review config: the same server, released client,
        single_eval.py and Evaluator; the agent is oeh_policy.vlabench_entry around the released client object. The
        teacher keeps OpenWAM's first four rows and corrects the next two with an absolute end-effector target."""
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("the OEH condition needs oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        sys.path.insert(0, str(fx.REPOSITORY / "python/oeh-policy/tests"))
        self.addCleanup(sys.path.remove, str(fx.REPOSITORY / "python/oeh-policy/tests"))
        from test_review_mode import KEY, FakeTeacher, assessment
        from oeh_policy.teacher import task_context
        from oeh_policy.vlabench_review import PROPOSAL_FRAME

        def one_arm(packet):
            current = packet["current_eef"]["left"]
            return {"edit": {"left": {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0],
                                      "gripper": "keep"}},
                    "target": {"left": {"position": current["position"], "quaternion_wxyz": current["quaternion_wxyz"],
                                        "gripper_closed": False}}}

        def student(packet, body):
            return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "aligned",
                    **one_arm(packet), "assessment": assessment(first=packet["decision"] == 0)}

        def lift(packet, body):
            fields = one_arm(packet)
            target = fields["target"]["left"]
            target["position"] = [p + d for p, d in zip(target["position"], [0, 0, .03])]
            return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "lift clear first",
                    **fields, "assessment": assessment(intent="misaligned")}

        host = self.host(success_after=6)
        teacher = FakeTeacher([student, lift])
        self.addCleanup(teacher.close)
        key = self.base / "secrets/openai.env"
        key.parent.mkdir()
        key.write_text(f"OPENAI_API_KEY={KEY}\n")
        frozen = fx.oeh_config(host, self.base / "review.frozen.json", kernel=KERNEL, teacher_url=teacher.url,
                               key_file=key)
        report, root = self.run_campaign(
            host, {DIRECT: fx.condition(host, DIRECT), REVIEW: fx.condition(host, "oeh", policy_config=frozen)},
            comparisons=[{"id": "direct_vs_oeh_review", "left": DIRECT, "right": REVIEW, "match_on": MATCH,
                          "require_equal": REQUIRE}])
        statuses = {row["condition"]: (row["status"], row["status_reason"]) for row in report["attempts"]}
        self.assertEqual(statuses, {DIRECT: ("completed", None), REVIEW: ("completed", None)})
        pair = report["matched_comparisons"][str(fx.EPISODE)]["direct_vs_oeh_review"]
        self.assertEqual(pair["status"], "matched", pair)
        self.assertIs(pair["initial_observation_identical"], True)  # one scene: the case seed decides its draws
        self.assertEqual((pair["native_success"], pair["action_counts"]), ([True, True], [6, 6]))
        self.assertEqual(pair["action_parity_first_divergence"], 4)  # the teacher's correction
        direct, review = (root / "attempts" / row["attempt_id"] for row in report["attempts"])
        proposed = [e["payload"]["action"] for e in rows(direct / "evidence/policy_events")
                    if e["kind"] == "action_proposed"]
        events = rows(review / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        payloads = lambda kind: [event["payload"] for event in events if event["kind"] == kind]  # noqa: E731
        executed = [item["action"] for item in payloads("action_executed")]
        self.assertEqual(executed[:4], proposed[:4])  # the student's rows: OpenWAM's own, byte for byte
        self.assertEqual([item["sha256"] for item in payloads("native_step_completed")],
                         [item["sha256"] for item in payloads("action_executed")])
        self.assertEqual([round(row[2] - executed[3][2], 4) for row in executed[4:]], [0.02, 0.03])  # 2 cm per row
        self.assertEqual([row[6:] for row in executed[4:]], [[0.04, 0.04], [0.04, 0.04]])
        for kind in ("oeh_admission", "oeh_receipt", "native_action_submitted"):
            self.assertEqual(kinds.count(kind), 6, kind)
        self.assertEqual([e["policy_input_sha256"] for e in payloads("observation")],
                         [e["sha256"] for e in payloads("policy_input")])  # both sides hashed the same projection
        native = json.loads((review / "evidence/native_result").read_text())
        self.assertEqual((native["policy_module"], native["native_steps"], native["success"]),
                         ("oeh_policy.vlabench_entry", 6, True))
        self.assertEqual(payloads("native_terminal_observed"), [{"native_steps": 6, "native_step_limit": 200,
                                                                 "success": True}])
        # The teacher: the case's task note, OpenWAM's 4-row proposal in VLABench's frame, 10 native steps per second,
        # three views, and nothing of the evaluator's.
        packets = [FakeTeacher.latest_packet(body) for body in teacher.requests]
        self.assertEqual(len(packets), 2)
        self.assertEqual(packets[0]["task_context"], task_context(fx.TASK, "vlabench"))
        self.assertEqual((packets[0]["student_proposal"]["rows"], packets[0]["student_proposal"]["frame"]),
                         (4, PROPOSAL_FRAME))
        self.assertEqual((packets[0]["max_episode_steps"], packets[0]["sim_time_s"]), (200, 0))
        self.assertEqual((packets[1]["native_step"], packets[1]["sim_time_s"]), (4, 0.4))
        self.assertEqual(set(packets[0]["current_eef"]), {"left"})
        self.assertEqual(packets[0]["current_eef"]["left"]["gripper_measured_opening"], 1.0)
        images = [part for part in teacher.requests[0]["input"][1]["content"] if part["type"] == "input_image"]
        self.assertEqual(len(images), 3)
        request = json.dumps(teacher.requests)
        for secret in ("progress_score", "intention_score", "detail_info", "native-episode", "case_seed",
                       str(case_seed(fx.TRACK, fx.TASK, fx.EPISODE)), "episode_config_sha256", fx.TRACK,
                       "consumed_step"):
            self.assertNotIn(secret, request)
        self.assertNotIn(KEY, (review / "evidence/oeh_policy_config").read_text())
        seal = json.loads((review / "evidence/oeh_runtime_seal").read_text())
        self.assertIn("events.jsonl", seal["files"])
        runtime = next((self.base / "review.frozen-runtime").iterdir())
        self.assertTrue(runtime.name.startswith(next(row["run_id"] for row in report["attempts"]
                                                      if row["condition"] == REVIEW) + "-"))
        for path in (root / "attempts").rglob("*"):
            if path.is_file():
                self.assertNotIn(KEY.encode(), path.read_bytes(), path)
        servers = [json.loads((attempt / "evidence/runtime_config_policy").read_text())["constructor_args"]
                   for attempt in (direct, review)]
        self.assertEqual(*({key: value for key, value in server.items() if key not in ("host", "port")}
                           for server in servers))
        env = json.loads((review / "evidence/runtime_config_env").read_text())
        self.assertEqual((env["differences"], env["effective"]["policy_module"]["name"]),
                         ([], "oeh_policy.vlabench_entry"))
        # Each review candidate is one fresh chunk: the released client's RESET, then a full chunk of requests.
        wire = [message["type"] for message in rows(review / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset", "reset", *["obs"] * 4, "reset", *["obs"] * 4])



@needs_client_deps
class VLABenchSharedServingTest(ServiceHost, unittest.TestCase):
    """Attempts on a shared OpenWAM service (`compute.serving`): the real `oeh_eval.shared_openwam` process over the
    fixture's fake server, started with the command `oeh-eval serve-openwam` builds from the campaign config, on this
    host (one GPU's service) or in a pool (an inference pod's, found through the pool's directory; advertised here on
    loopback)."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.host = fx.build(self.base / "host", success_after=8)
        patcher = patch.object(vlabench, "PINNED_VLABENCH_COMMIT", self.host.commit)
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
        argv = launcher["client"]["argv"]
        self.assertEqual(argv[argv.index("--host") + 1:argv.index("--port") + 2], ["127.0.0.1", "--port",
                                                                                 str(launcher["port"])])

    def test_a_direct_attempt_leases_a_session_of_this_hosts_service_and_starts_no_server(self):
        self.direct_on(None)

    def test_a_direct_attempt_leases_a_session_of_a_pool_service(self):
        self.direct_on("infer-vlabench")

    def test_direct_and_review_match_on_one_pool_service(self):
        """The exclusive matched pair (two whole 4-row chunks taken), each arm on its own session of one pooled
        service: the review arm executes exactly the direct arm's rows."""
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("the review condition needs oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        sys.path.insert(0, str(fx.REPOSITORY / "python/oeh-policy/tests"))
        self.addCleanup(sys.path.remove, str(fx.REPOSITORY / "python/oeh-policy/tests"))
        from test_review_mode import KEY, FakeTeacher, assessment

        def student(packet, body):
            current = packet["current_eef"]["left"]
            return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "aligned",
                    "edit": {"left": {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0],
                                      "gripper": "keep"}},
                    "target": {"left": {"position": current["position"], "quaternion_wxyz": current["quaternion_wxyz"],
                                        "gripper_closed": False}},
                    "assessment": assessment(first=packet["decision"] == 0)}
        teacher = FakeTeacher([student])
        self.addCleanup(teacher.close)
        key = self.base / "secrets/openai.env"
        key.parent.mkdir()
        key.write_text(f"OPENAI_API_KEY={KEY}\n")
        frozen = fx.oeh_config(self.host, self.base / "review.frozen.json", kernel=KERNEL, teacher_url=teacher.url,
                               key_file=key)
        conditions = {DIRECT: self.shared(fx.condition(self.host, DIRECT), "infer-vlabench"),
                      REVIEW: self.shared(fx.condition(self.host, "oeh", policy_config=frozen), "infer-vlabench")}
        report, command = self.run_shared(
            conditions, "infer-vlabench",
            comparisons=[{"id": "direct_vs_oeh_review", "left": DIRECT, "right": REVIEW, "match_on": MATCH,
                          "require_equal": REQUIRE}])
        for row in report["attempts"]:
            attempt = self.base / "out/attempts" / row["attempt_id"]
            self.assertEqual((row["status"], row["native"]["success"]), ("completed", True), row["status_reason"])
            self.assert_sealed_session(attempt, row, command)
        pair = report["matched_comparisons"][str(fx.EPISODE)]["direct_vs_oeh_review"]
        self.assertEqual(pair["status"], "matched", pair)
        self.assertEqual((pair["action_parity_exact"], pair["action_counts"]), (True, [8, 8]))
        self.assertEqual(len(teacher.requests), 2)


if __name__ == "__main__":
    unittest.main()
