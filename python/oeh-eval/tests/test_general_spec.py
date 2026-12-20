"""The general route's spec (ops/campaigns/general-trunk/make_general_spec.py): generated, compiled on a fixture pod
for several tasks, and the frozen policy configurations compared (docs/general-trunk/README.md, check 2)."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oeh_eval import general_shim
from oeh_eval.matrix import compile_matrix
from oeh_policy.general import profile

from test_default_spec import STEP_LIM, build_panel60_pod
from test_matrix import PINS, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
REFERENCE = PACKAGE / "examples/matrix/robodojo-r2-generalization-5090.yaml"
PANEL60 = PACKAGE / "examples/matrix/robodojo-review-panel60.yaml"
GENERATOR = PACKAGE / "ops/campaigns/general-trunk/make_general_spec.py"


def generator():
    spec = importlib.util.spec_from_file_location("make_general_spec", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GeneratedSpecTest(unittest.TestCase):
    def setUp(self):
        self.make = generator()
        self.reference = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))

    def test_the_system_spec_has_the_profile_and_nothing_per_task_or_from_the_truth(self):
        spec = self.make.build(self.reference, arm="system", panel="generalization")
        review = spec["review"]
        self.assertEqual(review["profile"], "general")
        self.assertEqual(review["rescue_skills"]["primitives"], ["move_to", "move_both", "set_opening", "locate"])
        self.assertTrue(review["takeover_program"]["observed_only"])
        self.assertNotIn("recipes", review["takeover_program"])
        for key in ("sim_truth", "rescue_auto", "replay_prefix", "task_protocol", "rescue_progress", "notes_store", "task"):
            self.assertNotIn(key, review)
        rd = spec["benchmarks"]["robodojo"]
        self.assertNotIn("step_limit_override", rd)
        self.assertNotIn("OEH_SCORE_DIAGNOSTICS", rd["launch_environment"])
        self.assertNotIn("stmem-hooks", rd["launch_environment"]["PYTHONPATH"])
        self.assertNotIn("score_diagnostics", spec["defaults"]["evidence"]["oeh"])
        self.assertEqual(rd["backend"]["plugin"], "wallx")
        self.assertEqual(rd["backend"]["task_id"], "general")
        self.assertEqual(spec["conditions"][0]["role"], "oeh_review")

    def test_every_panel_and_both_arms_carry_one_system(self):
        systems = {panel: self.make.build(self.reference, arm="system", panel=panel) for panel in self.make.PANELS}
        self.assertEqual(len({self.make.system_sha256(spec) for spec in systems.values()}), 1)
        self.assertEqual(len({json.dumps(spec["review"], sort_keys=True) for spec in systems.values()}), 1)
        base = self.make.build(self.reference, arm="base", panel="precision")
        self.assertNotIn("review", base)
        self.assertEqual(base["conditions"][0]["role"], "oeh_fast")
        self.assertEqual(base["benchmarks"]["robodojo"]["backend"], systems["precision"]["benchmarks"]["robodojo"]["backend"])
        self.assertNotIn("extra_info", base["benchmarks"]["robodojo"]["inputs"]["permitted_observations"])

    def test_robot_camera_constants_are_off_unless_asked_for(self):
        off = self.make.build(self.reference, arm="system", panel="generalization")
        self.assertNotIn("cameras", off["review"]["rescue_skills"]["locate"])
        on = self.make.build(self.reference, arm="system", panel="generalization", cameras="robot")
        self.assertEqual(on["review"]["rescue_skills"]["locate"]["cameras"], "robot")
        self.assertNotEqual(self.make.system_sha256(on), self.make.system_sha256(off))
        from oeh_policy.general import robot_cameras
        self.assertIs(robot_cameras.VERIFIED_IN_CALIBRATION_SCENE, False)  # turn the default on only with the record

    def test_the_published_task_id_reference_is_the_base_alone_and_outside_the_profile(self):
        reference = self.make.build(self.reference, arm="base", panel="nongen", published_task_id=True)
        self.assertNotIn("task_id", reference["benchmarks"]["robodojo"]["backend"])
        self.assertNotIn("review", reference)
        self.assertIn("published-task-id", reference["campaign_id"])
        self.assertEqual(reference["conditions"][0]["role"], "oeh_fast")
        base = self.make.build(self.reference, arm="base", panel="nongen")
        self.assertEqual(base["benchmarks"]["robodojo"]["backend"]["task_id"], "general")
        self.assertNotEqual(reference["state"], base["state"])
        with self.assertRaises(SystemExit):
            self.make.build(self.reference, arm="system", panel="nongen", published_task_id=True)

    def test_the_output_is_deterministic(self):
        first = yaml.safe_dump(self.make.build(self.reference, arm="system", panel="nongen"), sort_keys=False)
        second = yaml.safe_dump(self.make.build(self.reference, arm="system", panel="nongen"), sort_keys=False)
        self.assertEqual(first, second)


class CompiledConfigTest(unittest.TestCase):
    """Compile the system arm on the fixture pod and compare the policy configurations of different tasks."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        for name in ("fast", "review"):
            template = f"python/oeh-policy/examples/openwam-{name}.template.json"
            shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        shutil.copytree(REPO / "python/oeh-backend-wallx/oeh_backend_wallx",
                        self.pod["oeh"] / "python/oeh-backend-wallx/oeh_backend_wallx",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.ckpt = self.tmp / "wallx-ckpt"
        write(self.ckpt / "checkpoint/model.safetensors", "w")
        write(self.ckpt / "checkpoint/normalizer_action.pth", "n")
        text = PANEL60.read_text(encoding="utf-8")
        for key, pin in self.pod["heads"].items():
            text = text.replace(PINS[key], pin)
        data = yaml.safe_load(text)
        make = generator()
        general = make.build(yaml.safe_load(REFERENCE.read_text(encoding="utf-8")), arm="system", panel="generalization")
        # The fixture pod's own paths, panel and pins; the system (review block, backend, permitted inputs) is the
        # generator's, unchanged.
        data["conditions"] = general["conditions"]
        data["comparisons"] = []
        data["review"] = general["review"]
        data["defaults"]["compute"] = {"concurrency": 3, "policy_gpu": 0, "env_gpu": 0,
                                       "serving": {"mode": "external", "url": make.BACKEND["url"]}}
        data["defaults"]["decision_seconds"] = general["defaults"]["decision_seconds"]
        rd = data["benchmarks"]["robodojo"]
        rd["backend"] = {**general["benchmarks"]["robodojo"]["backend"], "ckpt_dir": str(self.ckpt)}
        rd["first_decision_seconds"] = general["benchmarks"]["robodojo"]["first_decision_seconds"]
        rd["inputs"]["permitted_observations"] = general["benchmarks"]["robodojo"]["inputs"]["permitted_observations"]
        self.data = data
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def compile(self, name, data):
        spec = write(self.tmp / f"{name}.yaml", yaml.safe_dump(data, sort_keys=False))
        return compile_matrix(spec, self.tmp / name, roots=self.pod["roots"], state=self.pod["state"], roles=["pilot", "real"])

    def configs(self, lock):
        out = {}
        for case in lock["cases"]:
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            out.setdefault(case["task"], frozen)
        return out

    def test_two_tasks_differ_in_the_detailed_description_and_nothing_else(self):
        configs = self.configs(self.compile("general", self.data))
        self.assertGreaterEqual(len(configs), 2)
        table = general_shim.load()
        agents = {task: profile.agent_config(cfg) for task, cfg in configs.items()}
        stripped = {task: profile.canonical(profile.without_description(agent)) for task, agent in agents.items()}
        self.assertEqual(len(set(stripped.values())), 1, "the agent configuration differs by task beyond the description")
        self.assertEqual(len({profile.config_sha256(cfg) for cfg in configs.values()}), 1)
        for task, cfg in configs.items():
            text = cfg["review"]["task_text"]["detailed_instruction"]
            self.assertEqual(text, table["tasks"][task]["detailed_instruction"])
            self.assertIsNone(cfg["review"].get("task"))
            self.assertNotIn("task_source", cfg["review"])
            # the task's name is nowhere in what the system is configured with, the description apart
            self.assertNotIn(task.encode(), stripped[task])
        # a _random variant has its base task's description, so the texts are fewer than the tasks, and more than one
        self.assertGreater(len({cfg["review"]["task_text"]["detailed_instruction"] for cfg in configs.values()}), 1)
        # what differs outside the agent configuration is the evaluation facility's, by name
        first, second = list(configs.values())[:2]
        differing = {key for key in set(first) | set(second) if first.get(key) != second.get(key)}
        self.assertLessEqual(differing - {"review"}, set(profile.FACILITY_KEYS))
        # the task file's step limit is not in the policy configuration: one ceiling for every task
        for cfg in configs.values():
            self.assertEqual(cfg["native_step_limit"], profile.EPISODE_STEP_CEILING)
            self.assertNotEqual(cfg["native_step_limit"], STEP_LIM)
            self.assertNotIn(str(STEP_LIM), cfg["native_step_limit_source"])
        self.assertNotIn("native_step_limit", profile.FACILITY_KEYS)

    def test_the_frozen_configuration_validates_and_names_the_profile(self):
        from oeh_policy.contracts import validate_config
        configs = self.configs(self.compile("general-validate", self.data))
        cfg = validate_config(next(iter(configs.values())))
        self.assertEqual(cfg["review"]["profile"], "general")
        self.assertEqual(cfg["backend"]["task_id"], "general")
        self.assertIsNone(cfg["review"].get("task"))

    def test_task_text_from_the_observation_leaves_no_text_in_the_configuration(self):
        data = json.loads(json.dumps(self.data))
        data["review"]["task_text"] = {"source": "observation"}
        configs = self.configs(self.compile("general-observation", data))
        blobs = {profile.canonical(profile.agent_config(cfg)) for cfg in configs.values()}
        self.assertEqual(len(blobs), 1, "with the description in the observation every task has the same configuration, whole")


if __name__ == "__main__":
    unittest.main()
