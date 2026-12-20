"""RoboTwin campaigns through the pinned `script/eval_policy.py` loop, end to end with fakes.

Each attempt runs for real: `oeh_eval.robotwin_launch` starts the fake OpenWAM server and the
RoboTwin client as subprocesses; the client loads the vendored pinned `eval_policy.py` through
the vendored OpenWAM `eval_policy_wrapper.py`, and condition 1 talks to the server with the
vendored official client over a real WebSocket. Only the simulator, the model and the conda
envs are fakes (see robotwin_fixture.py). No fixture result is a benchmark result.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pytest

from oeh_eval import campaign as campaign_module
from oeh_eval import robotwin, robotwin_client, robotwin_launch, runtime_config
from oeh_eval.campaign import run_campaign
from oeh_eval.contracts import AttemptPlan
from oeh_eval.record import plain
from oeh_eval.registry import load_config
from oeh_eval.report import _field as report_field
from oeh_eval.robotwin_client import NATIVE_SCHEMA

import robotwin_fixture as fx

KERNEL = os.environ.get("OEH_TEST_KERNEL", str(fx.REPOSITORY / "target/debug/oeh"))
HAS_OEH_POLICY = importlib.util.find_spec("oeh_policy") is not None
# What the vendored OpenWAM client and the fakes import; oeh-eval itself needs none of it.
MISSING = [name for name in ("numpy", "yaml", "websockets", "cv2", "PIL") if importlib.util.find_spec(name) is None]
needs_client_deps = unittest.skipIf(MISSING, f"RoboTwin client dependencies missing: {MISSING}")
MATCH = ["seed", "actual_layout", "initial_observation_sha256"]
REQUIRE = ["policy.policy_dir", "policy.policy_env", "policy.eval_env", "policy.checkpoint_dir",
           "model.checkpoint_sha256", "model.normalization_sha256", "inputs", "budgets", "compute"]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class FixtureSourcesTest(unittest.TestCase):
    """The vendored upstream files are the pinned ones, byte for byte."""

    def test_vendored_sources_match_their_manifest(self):
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        for tree, entry in manifest.items():
            for name, digest in entry["files"].items():
                self.assertEqual(fx.sha(fx.FIXTURES / tree / name), digest, name)
        self.assertEqual(manifest["RoboTwin"]["commit"], robotwin.PINNED_ROBOTWIN_COMMIT)

    def test_vendored_sources_match_pinned_checkouts_when_available(self):
        manifest = json.loads((fx.FIXTURES / "MANIFEST.json").read_text())
        roots = {"RoboTwin": os.environ.get("OEH_TEST_ROBOTWIN_ROOT"), "OpenWAM": os.environ.get("OEH_TEST_OPENWAM_ROOT"),
                 # the pod's assets/embodiments/aloha-agilex (downloaded, not in the RoboTwin checkout)
                 "RoboTwin/assets/embodiments/aloha-agilex": os.environ.get("OEH_TEST_ROBOTWIN_ASSETS")}
        if not any(roots.values()):
            self.skipTest("set OEH_TEST_ROBOTWIN_ROOT / OEH_TEST_OPENWAM_ROOT / OEH_TEST_ROBOTWIN_ASSETS "
                          "for the upstream byte comparison")
        for tree, root in roots.items():
            for name in manifest[tree]["files"] if root else ():
                if name == "LICENSE" and not (Path(root) / name).exists():
                    continue  # sparse checkouts may leave the license out
                self.assertEqual((Path(root) / name).read_bytes(), (fx.FIXTURES / tree / name).read_bytes(), name)

    def test_server_entry_matches_openwams_deploy_server(self):
        """oeh_eval.robotwin_server (libero_openwam) replaces the module-level build_server_from_config, parses
        the argv with the module's own `_build_argparser` and calls `main(argv)`; the fake matches the real one."""
        import ast
        tree = ast.parse((fx.FIXTURES / "OpenWAM/openwam/deploy/server.py").read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual([arg.arg for arg in functions["build_server_from_config"].args.args],
                         ["cfg", "ckpt_dir", "device", "ckpt_name"])
        self.assertEqual([arg.arg for arg in functions["main"].args.args], ["argv"])
        calls = [node for node in ast.walk(functions["main"]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "build_server_from_config"]
        self.assertEqual(len(calls), 1)  # a global-name call, so the module attribute swap takes effect
        self.assertEqual((calls[0].args, sorted(k.arg for k in calls[0].keywords)),
                         ([], ["cfg", "ckpt_dir", "ckpt_name", "device"]))
        deploy = (fx.FIXTURES / "OpenWAM/scripts/deploy.py").read_text()
        self.assertIn("sys.path.insert(0, str(PROJECT_ROOT))", deploy)
        self.assertIn('sys.path.insert(0, str(PROJECT_ROOT / "third_party"))', deploy)
        self.assertIn("from openwam.deploy.server import main", deploy)
        # `bash scripts/deploy.sh <ckpt_dir>` (the official RoboTwin serving command) adds only --ckpt-dir.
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

        real = flags((fx.FIXTURES / "OpenWAM/openwam/deploy/server.py").read_text())
        self.assertEqual(flags(fx.FAKE_SERVER), real)
        self.assertEqual(set(real) - runtime_config.SERVER_PATH_FLAGS, set(robotwin.SERVER_DEFAULTS))
        self.assertTrue(all(value is None for value in real.values()))  # overrides: nargs="*", parsed as []
        fake = ast.parse(fx.FAKE_SERVER)
        fake_build = next(node for node in fake.body if isinstance(node, ast.FunctionDef)
                          and node.name == "build_server_from_config")
        self.assertEqual([arg.arg for arg in fake_build.args.args], ["cfg", "ckpt_dir", "device", "ckpt_name"])
        # main's device without --device: the pinned deploy.yaml's.
        self.assertEqual(robotwin.deploy_device((fx.FIXTURES / "OpenWAM/configs/deploy.yaml").read_text()), "cuda:0")
        self.assertEqual(robotwin.deploy_device("server:\n  device: cpu\n"), "cuda")

    def test_pinned_loop_facts_the_adapter_relies_on(self):
        text = (fx.FIXTURES / "RoboTwin/script/eval_policy.py").read_text()
        self.assertIn("st_seed = 100000 * (1 + seed)", text)
        self.assertIn("test_num = 100", text)  # main's own denominator, untouched by the wrapper cap
        self.assertIn('file.write("\\n".join(map(str, np.array(suc_nums) / test_num)))', text)
        self.assertIn("return now_seed, TASK_ENV.suc", text)
        # The expert-check search the judge replays: a rejected seed advances it by one (unstable setup, another
        # error, expert failure; the fourth advance follows the episode), the kept seed is set up again for the policy.
        self.assertIn("expert_check = True", text)
        self.assertEqual(text.count("now_seed += 1"), 4)
        self.assertEqual(text.count("TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)"), 2)
        self.assertIn('save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{current_time}")', text)
        wrapper = (fx.FIXTURES / "OpenWAM/benchmarks/robotwin/eval_policy_wrapper.py").read_text()
        self.assertIn('kwargs["test_num"] = test_num', wrapper)


@needs_client_deps
class ExampleCampaignTest(unittest.TestCase):
    def setUp(self):
        self.example = json.loads((fx.PANEL.parent / "robotwin-campaign.json").read_text())

    def test_example_is_the_pilot_case_with_pinned_values(self):
        import yaml
        settings = self.example["benchmark_settings"]
        panel = json.loads(fx.PANEL.read_text())["benchmarks"]["robotwin"]["cases"]
        case = next(case for case in panel if case["case_id"] == self.example["task_panel"]["case_id"])
        for key in ("task_name", "task_config", "instruction_type", "native_step_limit", "test_num"):
            self.assertEqual(settings[key], case[key], key)
        self.assertEqual(self.example["seeds"], [case["seed"]])
        limits = yaml.safe_load((fx.FIXTURES / "RoboTwin/task_config/_eval_step_limit.yml").read_text())
        self.assertEqual(settings["native_step_limit"], limits[settings["task_name"]])
        task_config = yaml.safe_load((fx.FIXTURES / f"RoboTwin/task_config/{settings['task_config']}.yml").read_text())
        cameras = yaml.safe_load((fx.FIXTURES / "RoboTwin/task_config/_camera_config.yml").read_text())
        camera = settings["camera"]
        self.assertEqual({key: camera[key] for key in task_config["camera"]}, task_config["camera"])
        self.assertEqual(camera["head"], cameras[camera["head_camera_type"]])
        self.assertEqual(camera["wrist"], cameras[camera["wrist_camera_type"]])
        self.assertEqual(settings["source_commit"], robotwin.PINNED_ROBOTWIN_COMMIT)

    def test_example_conditions_share_everything_but_the_policy_route(self):
        conditions = self.example["conditions"]
        self.assertEqual(list(conditions), ["openwam_direct", "openwam_oeh_fast", "openwam_oeh_hybrid"])
        self.assertEqual([row["policy"]["kind"] for row in conditions.values()], ["openwam_direct", "oeh", "oeh"])
        pins = json.loads((fx.PANEL.parents[1] / "ops/openwam-model-pins.json").read_text())
        files = {entry["path"]: entry["sha256"] for model in pins if model["repo"].endswith("RoboTwin-Full")
                 for entry in model["files"]}
        weight_set = hashlib.sha256(files["checkpoint_step_118655.safetensors"].encode()).hexdigest()
        for row in conditions.values():
            self.assertEqual(row["model"]["checkpoint_sha256"], weight_set)
            self.assertEqual(row["model"]["normalization_sha256"], files["normalization_stats.npy"])
            self.assertEqual(row["inputs"]["action_fields"], fx.EE16)
            self.assertEqual(row["budgets"], conditions["openwam_direct"]["budgets"])
            self.assertEqual(row["compute"], conditions["openwam_direct"]["compute"])
        self.assertEqual([c["id"] for c in self.example["comparisons"]], ["direct_vs_oeh_fast", "oeh_fast_vs_oeh_hybrid"])
        settings = self.example["benchmark_settings"]
        for mode, condition in (("fast", "openwam_oeh_fast"), ("hybrid", "openwam_oeh_hybrid")):
            template = json.loads((fx.REPOSITORY / f"python/oeh-policy/examples/robotwin-{mode}.template.json")
                                  .read_text())
            native = template["robotwin"]
            self.assertEqual(template["native_step_limit"], settings["native_step_limit"], mode)
            self.assertEqual({key: native[key] for key in ("task_name", "task_config", "instruction_type", "seed")},
                             {**{key: settings[key] for key in ("task_name", "task_config", "instruction_type")},
                              "seed": self.example["seeds"][0]}, mode)
            self.assertFalse({"host", "port"} & set(native), mode)  # the launcher assigns them per attempt
            self.assertEqual(native["expected_checkpoint_sha256"], files["checkpoint_step_118655.safetensors"])
            self.assertEqual(Path(native["official_wrapper_path"]).parent,
                             Path(conditions["openwam_direct"]["policy"]["dir"]))
            self.assertEqual(Path(native["root"]), Path(self.example["benchmark_root"]))
            self.assertEqual(Path(native["openwam_root"]), Path(self.example["openwam_root"]))
            self.assertEqual(Path(conditions[condition]["configuration"]["policy_config"]).parent,
                             Path(template["output"]).parent, mode)
            # The runtime wall is the campaign attempt wall; the hybrid's decisions are the Codex brain's 180 s,
            # its first (the VLA's warm-up) the official client's request_timeout 300 s, as the fast one's every.
            self.assertEqual(template["wall_seconds"], conditions[condition]["budgets"]["wall_seconds"], mode)
            self.assertEqual((template["decision_seconds"], template.get("first_decision_seconds")),
                             {"fast": (300, None), "hybrid": (180, 300)}[mode], mode)
        hybrid = conditions["openwam_oeh_hybrid"]
        self.assertEqual(hybrid["model"]["gpt_model_id"], template["brain"]["model"])
        self.assertTrue(hybrid["model"]["gpt_provider"].startswith("codex"))  # the quota gate keys on it
        self.assertEqual(hybrid["model"]["codex_weekly_quota_max_percent"], 85)
        self.assertEqual(hybrid["configuration"]["codex_home"], "/workspace/oeh-campaign/codex-home")
        self.assertEqual(template["primitives"]["left_xyz_bounds"], "READ_FROM_PINNED")  # derived at freeze
        for name in ("openwam_direct", "openwam_oeh_fast"):
            self.assertNotIn("gpt_model_id", conditions[name]["model"])
            self.assertNotIn("codex_home", conditions[name]["configuration"])

    def test_example_conditions_pass_preflight_once_filled_on_a_host(self):
        """The pod fill steps on a fixture host: paths, identities, the freezes of both OEH templates."""
        if not HAS_OEH_POLICY:
            self.skipTest("the OEH conditions' freeze needs oeh_policy")
        from libero_world import scripted_codex
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            host = fx.build(base)
            text = json.dumps(self.example)
            for old, new in (("/workspace/oeh-campaign/RoboDojo/XPolicyLab/policy/OpenWAM/OpenWAM", str(host.openwam)),
                             ("/workspace/oeh-campaign/RoboTwin", str(host.robotwin)),
                             ("/workspace/oeh-campaign/envs/openwam", str(host.openwam_env)),
                             ("/workspace/oeh-campaign/envs/robotwin", str(host.robotwin_env)),
                             ("/workspace/oeh-campaign/checkpoints/OpenWAM-Alpha-Sim-RoboTwin-Full", str(host.checkpoint)),
                             ("/workspace/oeh-campaign/robotwin-asset-fingerprint.json", str(host.assets)),
                             ("/workspace/oeh-campaign/codex-home", str(base / "codex-home")),
                             ("/workspace/oeh-campaign/campaign/robotwin-pilot", str(base / "pilot"))):
                text = text.replace(old, new)
            data = json.loads(text)
            data["assets"] = {str(host.assets): fx.sha(host.assets)}
            data["task_panel"].update(path=str(host.panel), sha256=fx.sha(host.panel))
            data["benchmark_settings"]["source_commit"] = host.commit
            (base / "pilot").mkdir()
            kernel = base / "oeh-kernel"
            kernel.write_bytes(b"fixture kernel: the attempts stop at preflight")
            providers, home = scripted_codex(base, [])
            for condition_id, mode in (("openwam_oeh_fast", "fast"), ("openwam_oeh_hybrid", "hybrid")):
                frozen = fx.oeh_config(host, base / "pilot" / f"{mode}.frozen.json", kernel=str(kernel), mode=mode,
                                       providers=providers)
                data["conditions"][condition_id]["configuration"]["configuration_ref"] = fx.sha(frozen)
            for condition in data["conditions"].values():
                condition["model"].update(checkpoint_sha256=fx.weight_set(host),
                                          normalization_sha256=fx.sha(host.checkpoint / "normalization_stats.npy"))
                condition["compute"].update({key: "fixture" for key, value in condition["compute"].items()
                                             if str(value).startswith("FILL_")})
            self.assertNotIn("FILL_", json.dumps(data))
            path = base / "example.json"
            path.write_text(json.dumps(data))
            with patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", host.commit), \
                    patch.dict(os.environ, {"OEH_CODEX_HOME": str(home)}):
                config = load_config(path)
                self.assertEqual(config.freeze_shared()["native_step_limit"], 900)
                for condition_id in config.conditions:
                    plan = AttemptPlan(f"oeheval-x-0-{condition_id}", "development", config.scenario(0, condition_id),
                                       config.conditions[condition_id], base / condition_id)
                    self.assertEqual(config.make_scenario().preflight(plan), [], condition_id)
                for comparison in config.comparisons:  # every compared field exists in the sealed spec
                    for condition_id in (comparison.left, comparison.right):
                        spec = plain(config.conditions[condition_id])
                        for field in comparison.require_equal:
                            self.assertIsNotNone(report_field(spec, field), f"{comparison.id}: {field}")


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base)
        self.patch = patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", self.host.commit)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def config(self, name="campaign.json", **kwargs):
        return fx.campaign(self.host, {"openwam_direct": fx.condition(self.host, "openwam_direct")},
                           self.base / name, **kwargs)

    def test_campaign_binds_exactly_one_frozen_panel_case(self):
        load_config(self.config())
        for key, value, message in (("native_step_limit", 400, "native_step_limit differs"),
                                    ("instruction_type", "seen", "instruction_type differs"),
                                    ("task_config", "demo_randomized", "task_config differs"),
                                    ("seeds", [1], "seeds must be exactly"),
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
        path = self.config("start.json", panel_edit=lambda case: case.update(native_seed_start=100001))
        with self.assertRaisesRegex(ValueError, "native seed 100000"):
            load_config(path)

    def test_only_the_unmodified_pin_runs(self):
        path = self.config()
        self.patch.stop()
        with self.assertRaisesRegex(ValueError, "unmodified pin"):
            load_config(path)
        self.patch.start()
        (self.host.robotwin / "envs/_base_task.py").write_text("# locally patched\n")
        with self.assertRaisesRegex(ValueError, "tracked modifications"):
            load_config(path).freeze_shared()

    def test_frozen_oeh_config_must_name_this_campaign(self):
        policy_config, kernel = self.base / "oeh.json", self.base / "oeh-kernel"
        kernel.write_text("fixture kernel\n")
        policy_config.write_text(json.dumps({
            "schema": "oeh.policy.v1", "benchmark": "robotwin", "mode": "fast", "embodiment": "single_arm_eef",
            "native_step_limit": 900, "max_chunk_steps": 1, "kernel": str(kernel), "output": str(self.base / "runtime"),
            "checkpoint_sha256": fx.sha(self.host.checkpoint / "checkpoint_step_118655.safetensors"),
            "normalization_sha256": fx.sha(self.host.checkpoint / "normalization_stats.npy"),
            "robotwin": {"root": str(self.host.robotwin), "openwam_root": str(self.host.openwam),
                         "official_wrapper_path": str(self.host.client_dir / "eval_policy_wrapper.py"),
                         "official_client_path": str(self.host.client_dir / "openwam2robotwin_interface.py"),
                         "checkpoint_file": str(self.host.checkpoint / "checkpoint_step_118655.safetensors"),
                         "normalization_file": str(self.host.checkpoint / "normalization_stats.npy"),
                         "task_name": "adjust_bottle", "task_config": "demo_clean", "seed": 0,
                         "instruction_type": "unseen", "action_type": "ee", "port": 8848}}))
        path = fx.campaign(self.host, {"oeh": fx.condition(self.host, "oeh", policy_config=policy_config)},
                           self.base / "oeh-campaign.json")
        config = load_config(path)
        plan = AttemptPlan("oeheval-stack_bowls_two-0-oeh", "development", config.scenario(0, "oeh"),
                           config.conditions["oeh"], self.base / "attempt")
        issues = config.make_scenario().preflight(plan)
        self.assertEqual(issues, ["OEH embodiment profile must be dual_arm_ee16 for RoboTwin",
                                  "OEH policy config robotwin.task_name differs from the campaign",
                                  "OEH policy config must not pin the per-attempt server host/port",
                                  "OEH policy config does not pin oeh_policy/robotwin_entry.py in identity_files"])
        data = json.loads(policy_config.read_text())
        data.update(embodiment={"profile": "dual_arm_ee16"},
                    identity_files={"/workspace/oeh/python/oeh-policy/oeh_policy/robotwin_entry.py": "0" * 64})
        data["robotwin"].update(task_name="stack_bowls_two")
        del data["robotwin"]["port"]
        policy_config.write_text(json.dumps(data))
        self.assertEqual(config.make_scenario().preflight(plan), [])
        for output in ("runtime", "~/runtime"):  # the runtime would resolve it in the RoboTwin checkout
            policy_config.write_text(json.dumps({**data, "output": output}))
            self.assertEqual(config.make_scenario().preflight(plan), ["OEH policy config output must be an absolute path"])
        data["mode"] = "slow"
        policy_config.write_text(json.dumps(data))
        self.assertEqual(config.make_scenario().preflight(plan),
                         ["OEH policy config mode 'slow'; RoboTwin runs fast, hybrid or review"])
        # A review condition names its frozen teacher's model, and only a review condition has one; the credential
        # file its teacher's transport reads must exist on this host.
        accounts = self.base / "codex-accounts.txt"
        review = {"teacher": {"model": "teacher-x", "codex_accounts_file": str(accounts)}}
        policy_config.write_text(json.dumps({**data, "mode": "review", "review": review}))
        self.assertEqual(config.make_scenario().preflight(plan), [
            "model.teacher_model_id None must name the frozen review teacher's model 'teacher-x' (and only a review "
            "condition has one)",
            f"the review teacher's credential file {str(accounts)!r} does not exist on this host"])
        accounts.write_text("/fixture/codex-login\n")
        plan.condition.model["teacher_model_id"] = "teacher-x"
        self.assertEqual(config.make_scenario().preflight(plan), [
            f"model identity missing {name}" for name in ("teacher_provider", "teacher_inputs", "usage_source")
            if name not in plan.condition.model])
        plan.condition.model.update(teacher_provider="Codex app-server (reasoning xhigh)", teacher_inputs=["cam_head"],
                                    usage_source="Codex app-server usage per call")
        self.assertEqual(config.make_scenario().preflight(plan), [])
        with patch("oeh_eval.robotwin.reviewable", lambda: ("robodojo",)):  # the registry gates the mode
            self.assertEqual(config.make_scenario().preflight(plan),
                             ["OEH policy config mode 'review'; RoboTwin runs fast or hybrid"])
        policy_config.write_text(json.dumps({**data, "mode": "fast"}))
        self.assertEqual(config.make_scenario().preflight(plan), [
            "model.teacher_model_id 'teacher-x' must name the frozen review teacher's model None (and only a review "
            "condition has one)"])

    def test_hybrid_preflight_needs_its_codex_home_quota_gate_and_gpt_identity(self):
        if not HAS_OEH_POLICY:
            self.skipTest("the hybrid freeze needs oeh_policy")
        from libero_world import scripted_codex
        kernel = self.base / "oeh-kernel"
        kernel.write_bytes(b"fixture kernel: the attempt stops at preflight")
        providers, home = scripted_codex(self.base, [])
        hybrid = fx.oeh_config(self.host, self.base / "hybrid.frozen.json", kernel=str(kernel), mode="hybrid",
                               providers=providers)
        frozen = json.loads(hybrid.read_text())
        self.assertEqual(frozen["brain"]["provider_declaration"]["env"], "OEH_CODEX_HOME")
        self.assertTrue(frozen["primitives"]["bounds_source"].startswith("oeh_policy.robotwin_bounds v1"))

        def issues(condition, name="hybrid.json"):
            config = load_config(fx.campaign(self.host, {"hybrid": condition}, self.base / name))
            plan = AttemptPlan("oeheval-stack_bowls_two-0-hybrid", "development", config.scenario(0, "hybrid"),
                               config.conditions["hybrid"], self.base / "attempt")
            return config.make_scenario().preflight(plan)

        good = fx.condition(self.host, "oeh", policy_config=hybrid, gpt=True, codex_home=home)
        with patch.dict(os.environ, {"OEH_CODEX_HOME": str(home)}):
            self.assertEqual(issues(good), [])
            missing = issues(fx.condition(self.host, "oeh", policy_config=hybrid, gpt=True))
            self.assertEqual(missing, ["hybrid condition needs configuration.codex_home naming the existing Codex "
                                       "login directory its runtime reads as OEH_CODEX_HOME"])
            unnamed = issues(fx.condition(self.host, "oeh", policy_config=hybrid, codex_home=home))
            self.assertTrue(any("gpt_model_id None must name the frozen slow brain's model 'gpt-6-sol'" in issue
                                for issue in unnamed), unnamed)
            ungated = fx.condition(self.host, "oeh", policy_config=hybrid, gpt=True, codex_home=home)
            ungated["model"]["gpt_provider"] = "openai"
            del ungated["model"]["codex_weekly_quota_max_percent"]
            self.assertEqual(issues(ungated), ["a codex_exec hybrid needs model.gpt_provider naming codex, so the "
                                               "campaign's quota gate probes its login"])
        direct = fx.condition(self.host, "openwam_direct", gpt=True)
        self.assertEqual(issues(direct, "direct.json"), ["only the hybrid OEH condition has a slow brain: "
                                                         "model.gpt_model_id must be absent"])
        with patch.dict(os.environ, {"OEH_CODEX_HOME": str(self.base)}):
            other = issues(good)
            self.assertEqual(len(other), 1)
            self.assertIn("is not the OEH_CODEX_HOME the campaign's quota gate probes", other[0])
        with patch.dict(os.environ, {"OEH_CODEX_HOME": str(home)}):
            fast = fx.oeh_config(self.host, self.base / "fast.frozen.json", kernel=str(kernel))
            self.assertTrue(any("gpt_model_id 'gpt-6-sol' must name the frozen slow brain's model None" in issue
                                for issue in issues(fx.condition(self.host, "oeh", policy_config=fast, gpt=True))))
            del frozen["brain"]["provider_declaration"]
            hybrid.write_text(json.dumps(frozen))
            self.assertEqual(issues(good), ["frozen hybrid config lacks brain.provider_declaration (freeze it with "
                                            "oeh_policy.robotwin_freeze)"])

    def test_step_limit_comes_from_the_pinned_files(self):
        self.assertEqual(robotwin.flat_int_yaml(self.host.robotwin / "task_config/_eval_step_limit.yml")["stack_bowls_two"], 900)
        overrides = self.host.client_dir / "step_limits.yml"
        overrides.write_text(overrides.read_text() + "stack_bowls_two: 64\n")
        with self.assertRaisesRegex(ValueError, "pinned step limit 64"):
            load_config(self.config()).freeze_shared()
        overrides.write_text("stack_bowls_two: [not, an, int]\n")
        with self.assertRaisesRegex(ValueError, "task: int"):
            load_config(self.config()).freeze_shared()


class JudgeTest(unittest.TestCase):
    """The per-episode native count decides; `_result.txt`'s ÷100 and the log must agree with it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.host = fx.build(self.base)
        with patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", self.host.commit):
            self.config = load_config(fx.campaign(self.host, {"openwam_direct": fx.condition(self.host, "openwam_direct")},
                                                  self.base / "campaign.json"))
        self.plan = AttemptPlan("oeheval-stack_bowls_two-0-openwam_direct", "development",
                                self.config.scenario(0, "openwam_direct"), self.config.conditions["openwam_direct"],
                                self.base / "attempt")
        self.plan.output.mkdir()
        self.run = self.plan.attempt_id + ".r0123abcd"
        self.config.runs[self.plan.attempt_id] = self.run  # what launch() records for the judge

    def tearDown(self):
        self.temp.cleanup()

    def write(self, *, suc=1, rate=None, seed=100000, log_seeds=None, verdict=None, run=None, **native):
        result = robotwin.result_root(self.config, self.plan, run or self.run) / "2026-09-24 12:00:00/_result.txt"
        result.parent.mkdir(parents=True)
        result.write_text("Timestamp: 2026-09-24 12:00:00\n\nInstruction Type: unseen\n\n" +
                          (rate if rate is not None else ("0.01" if suc else "0.0")))
        native.setdefault("setup_calls", [{"seed": s, "outcome": "failed", "error": "UnStableError"}
                                          for s in range(100000, seed)] + [{"seed": seed, "outcome": "completed"}] * 2)
        data = {"schema": NATIVE_SCHEMA, "task": "stack_bowls_two", "task_config": "demo_clean",
                "policy_name": "openwam2robotwin_interface", "ckpt_setting": self.run,
                "instruction_type": "unseen", "requested_seed": 0, "requested_seed_start": 100000, "test_num": 1,
                "task_env_test_num": 1, "returned_now_seed": seed + 1, "returned_suc": suc, "suc": suc,
                "actual_seed": seed, "policy_resets": [seed], "eval_calls": 3, "native_steps": 3 if suc else 900,
                "step_lim": 900, "eval_success": bool(suc), "cwd": str(self.host.robotwin), **native}
        (self.plan.output / "native-episode.json").write_text(json.dumps(data))
        verdict = verdict or ("\x1b[92mSuccess!\x1b[0m" if suc else "\x1b[91mFail!\x1b[0m")
        seeds = log_seeds if log_seeds is not None else [seed]
        log = ["[eval_policy_wrapper] overriding RoboTwin eval test_num=1",
               "step: \x1b[92m1 / 900\x1b[0m\rstep: \x1b[92m2 / 900\x1b[0m\r" + verdict]
        log += [f"Success rate: \x1b[96m{suc}/1\x1b[0m => {100.0 * suc}%, current seed: \x1b[90m{s}\x1b[0m" for s in seeds]
        log += [f"Data has been saved to {result.relative_to(self.host.robotwin)}"]
        (self.plan.output / "runner.log").write_text("\n".join(log) + "\n")
        return result

    def judge(self, result):
        return self.config.make_judge().read_native(self.plan, result)

    def test_success_reads_one_hundredth_in_result_txt_and_is_consistent(self):
        outcome = self.judge(self.write(suc=1))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertIs(outcome.success, True)
        self.assertEqual((outcome.score, outcome.actual_layout), (1.0, "100000"))
        self.assertEqual(outcome.evidence_path, self.plan.output / "native-episode.json")

    def test_failure_is_judged_from_the_count(self):
        outcome = self.judge(self.write(suc=0))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertIs(outcome.success, False)

    def test_seeds_the_expert_check_rejected_are_skipped_and_the_kept_seed_is_judged(self):
        """pick_diverse_bottles on the pod: the expert failed 100000-100001, 100002-100004 would not set up."""
        trail = ([{"seed": s, "outcome": "completed"} for s in (100000, 100001)]
                 + [{"seed": s, "outcome": "failed", "error": "UnStableError"} for s in (100002, 100003, 100004)]
                 + [{"seed": 100005, "outcome": "completed"}] * 2)
        outcome = self.judge(self.write(suc=0, seed=100005, setup_calls=trail))
        self.assertTrue(outcome.valid, outcome.reason)
        self.assertEqual((outcome.success, outcome.actual_layout), (False, "100005"))

    def test_inconsistent_or_missing_evidence_is_unjudged(self):
        cases = {"1.0": dict(rate="1.0"), "success count 1 / 100": dict(suc=1, rate="0.0"),
                 "integer 0 or 1": dict(suc=2, rate="0.02"), "test_num": dict(test_num=100),
                 "one `current seed": dict(log_seeds=[100000, 100000]),
                 "verdict": dict(verdict="\x1b[91mFail!\x1b[0m"),
                 "outside this panel seed's block [100000, 200000)": dict(seed=200000, setup_calls=[]),
                 "records no setup_demo trail": dict(setup_calls=None),
                 "trail [100000] is not": dict(setup_calls=[{"seed": 100000, "outcome": "completed"}]),
                 "from 100000 to the kept seed 100003": dict(seed=100003, setup_calls=[
                     {"seed": 100000, "outcome": "completed"}, {"seed": 100002, "outcome": "failed"},
                     {"seed": 100003, "outcome": "completed"}, {"seed": 100003, "outcome": "completed"}]),
                 "trail [100000, 100000, 100001, 100001] is not": dict(seed=100001, setup_calls=[
                     {"seed": 100000, "outcome": "failed"}, {"seed": 100000, "outcome": "failed"},
                     {"seed": 100001, "outcome": "completed"}, {"seed": 100001, "outcome": "completed"}]),
                 "the kept seed sets up twice": dict(setup_calls=[{"seed": 100000, "outcome": "failed"},
                                                                  {"seed": 100000, "outcome": "completed"}]),
                 "ckpt_setting": dict(ckpt_setting="oeheval-stack_bowls_two-0-openwam_direct"),
                 "not under this execution's": dict(run="oeheval-stack_bowls_two-0-openwam_direct.rffffffff")}
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                for path in (self.plan.output, robotwin.result_root(self.config, self.plan, self.run).parent):
                    if path.exists():
                        for item in sorted(path.rglob("*"), reverse=True):
                            item.unlink() if item.is_file() else item.rmdir()
                outcome = self.judge(self.write(**kwargs))
                self.assertFalse(outcome.valid)
                self.assertIn(reason, outcome.reason)
        (self.plan.output / "native-episode.json").unlink()
        self.assertIn("native-episode.json", self.judge(None).reason)

    def test_an_attempt_this_process_never_launched_is_unjudged(self):
        result = self.write(suc=1)
        del self.config.runs[self.plan.attempt_id]
        outcome = self.judge(result)
        self.assertFalse(outcome.valid)
        self.assertIn("no execution of oeheval-stack_bowls_two-0-openwam_direct was launched", outcome.reason)


@needs_client_deps
class LauncherTest(unittest.TestCase):
    def test_runtime_policy_config_is_single_eval_sh_sed(self):
        import yaml
        template = (fx.FIXTURES / "OpenWAM/benchmarks/robotwin/policy_config.yml").read_text()
        text = robotwin_launch.runtime_policy_config(template, "127.0.0.1", 50123)
        self.assertIn('host: "127.0.0.1"\n', text)
        self.assertIn("port: 50123\n", text)
        self.assertEqual(yaml.safe_load(text) | {"host": "127.0.0.1", "port": 8848}, yaml.safe_load(template))

    def test_server_environment_drops_what_only_the_client_may_see(self):
        spec = {"server": {"environment": {"CUDA_VISIBLE_DEVICES": "0"},
                           "unset": ["OEH_CODEX_HOME", "OEH_POLICY_CONFIG"]}}
        env = robotwin_launch.server_environment(spec, {"OEH_CODEX_HOME": "/codex-home", "PATH": "/bin",
                                                        "OEH_POLICY_CONFIG": "/frozen.json"})
        self.assertEqual(env, {"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "0"})

    def test_client_environment_mirrors_single_eval_sh(self):
        spec = {"client": {"python": "/envs/robotwin/bin/python", "pythonpath": ["/RoboTwin", "/OpenWAM/benchmarks/robotwin"],
                           "environment": {"ROBOTWIN_TEST_NUM": "1"}, "unset": ["ROBOTWIN_RUNTIME_ROOT"]}}
        env = robotwin_launch.client_environment(spec, {"PYTHONPATH": "/extra", "ROBOTWIN_RUNTIME_ROOT": "/tmp/x",
                                                        "TMPDIR": "/scratch"})
        self.assertEqual(env["PYTHONPATH"], "/RoboTwin:/OpenWAM/benchmarks/robotwin:/extra")
        self.assertEqual(env["MPLCONFIGDIR"], "/scratch/matplotlib")
        self.assertNotIn("ROBOTWIN_RUNTIME_ROOT", env)
        self.assertEqual(robotwin_launch.client_environment(spec, {})["PYTHONPATH"],
                         "/RoboTwin:/OpenWAM/benchmarks/robotwin:")


@needs_client_deps
class RoboTwinCampaignTest(unittest.TestCase):
    """Real launcher, server, client and pinned loop; fake simulator and model."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def host(self, **kwargs):
        host = fx.build(self.base / "host", **kwargs)
        patcher = patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)
        return host

    def run_campaign(self, host, conditions, name="out", **kwargs):
        path = fx.campaign(host, conditions, self.base / f"{name}.json", **kwargs)
        return run_campaign(load_config(path), self.base / name), self.base / name

    def oeh(self, host, name="fast", **kwargs):
        if not HAS_OEH_POLICY or not Path(KERNEL).is_file():
            self.skipTest("OEH conditions need oeh_policy and a built kernel (OEH_TEST_KERNEL)")
        return fx.oeh_config(host, self.base / f"{name}.frozen.json", kernel=KERNEL, **kwargs)

    def attempt(self, root, row):
        return root / "attempts" / row["attempt_id"]

    def test_direct_condition_runs_the_pinned_loop_and_is_judged_from_the_native_count(self):
        host = self.host()
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], True)
        self.assertEqual(row["native"]["actual_layout"], "100000")
        attempt = self.attempt(root, row)
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["suc"], native["test_num"], native["actual_seed"]), (1, 1, 100000))
        self.assertEqual((attempt / "evidence/native_result_txt").read_text().split("\n")[-1], "0.01")
        # The pinned main() named its output after the execution's run id (its ckpt_setting).
        self.assertRegex(row["run_id"], rf"^{row['attempt_id']}\.r[0-9a-f]{{8}}$")
        self.assertEqual(native["ckpt_setting"], row["run_id"])
        result = next((host.robotwin / "eval_result/stack_bowls_two/openwam2robotwin_interface/demo_clean"
                       / row["run_id"]).rglob("_result.txt"))
        self.assertEqual(result.read_bytes(), (attempt / "evidence/native_result_txt").read_bytes())
        events = rows(attempt / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        self.assertEqual(kinds.count("observation"), 3)
        self.assertEqual(kinds.count("action_proposed"), 3)
        self.assertEqual(kinds.count("native_step_completed"), 3)
        self.assertNotIn("action_executed", kinds)  # no OEH receipt exists in condition 1
        self.assertEqual(kinds.count("initial_layout"), 1)
        self.assertEqual([e["payload"]["seed"] for e in events if e["kind"] == "native_reset_completed"],
                         [100000, 100000])  # expert check, then the policy episode
        observation = next(e["payload"] for e in events if e["kind"] == "observation")
        self.assertEqual(observation["fields"], ["instruction", "state", "vision"])
        self.assertEqual(set(observation["descriptor"]["vision"]), {"cam_head", "cam_left_wrist", "cam_right_wrist"})
        self.assertNotIn("policy_input_sha256", observation)
        env = json.loads((attempt / "evidence/runtime_config_env").read_text())
        self.assertEqual(env["differences"], [])
        self.assertEqual((env["effective"]["step_lim"], env["effective"]["test_num"]), (900, 1))
        self.assertEqual(env["effective"]["policy_name"], "openwam2robotwin_interface")
        client_python = os.environ.get("OEH_TEST_ROBOTWIN_PYTHON")
        if client_python:  # the client really ran under that interpreter (the RoboTwin env's is 3.10)
            version = subprocess.check_output([client_python, "-c", "import sys; print(sys.version.split()[0])"],
                                              text=True).strip()
            self.assertEqual(env["effective"]["python_version"], version)
        server = json.loads((attempt / "evidence/runtime_config_policy").read_text())
        self.assertEqual((server["entry"], server["differences"]), ("openwam_server", []))
        built = server["constructor_args"]
        self.assertEqual((built["ckpt_name"], built["device"], built["deploy_config"]),
                         ("checkpoint_step_118655.safetensors", "cuda:0", str(host.openwam / "configs/deploy.yaml")))
        self.assertEqual(built["server_args"], robotwin.SERVER_DEFAULTS)  # deploy.sh's: no inference flag
        self.assertEqual(built["deploy_cfg"]["device"], "cuda:0")
        self.assertEqual(server["expected"]["deploy_config_sha256"], fx.sha(host.openwam / "configs/deploy.yaml"))
        spec = json.loads((attempt / "evidence/robotwin_launch").read_text())
        self.assertIn("OEH_CODEX_HOME", spec["server"]["unset"])
        self.assertIn("OEH_CODEX_HOME", spec["client"]["unset"])
        launcher = json.loads((attempt / "evidence/launcher_report").read_text())
        self.assertEqual((launcher["status"], launcher["client"]["returncode"]), (0, 0))
        self.assertEqual(launcher["server"]["pong"]["type"], "pong")
        self.assertEqual(row["runtime_config"]["openwam"]["ckpt_dir"], str(host.checkpoint))
        wire = [message["type"] for message in rows(attempt / "fake-server-wire.jsonl")]
        self.assertEqual(wire, ["ping", "ping", "reset", "reset", "obs", "obs", "obs"])  # nothing carries success

    def test_direct_and_oeh_fast_are_one_matched_pair(self):
        host = self.host()
        fast = self.oeh(host)
        report, root = self.run_campaign(
            host, {"openwam_direct": fx.condition(host, "openwam_direct"),
                   "openwam_oeh_fast": fx.condition(host, "oeh", policy_config=fast)},
            comparisons=[{"id": "direct_vs_oeh_fast", "left": "openwam_direct", "right": "openwam_oeh_fast",
                          "match_on": MATCH, "require_equal": REQUIRE}])
        statuses = {row["condition"]: (row["status"], row["status_reason"]) for row in report["attempts"]}
        self.assertEqual(statuses, {"openwam_direct": ("completed", None), "openwam_oeh_fast": ("completed", None)})
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_fast"]
        self.assertEqual(pair["status"], "matched", pair)
        self.assertIs(pair["action_parity_exact"], True)
        self.assertEqual(pair["action_counts"], [3, 3])
        direct, oeh = (self.attempt(root, row) for row in report["attempts"])
        self.assertEqual((direct / "fake-server-wire.jsonl").read_text(), (oeh / "fake-server-wire.jsonl").read_text())
        events = rows(oeh / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        for kind in ("oeh_admission", "oeh_receipt", "action_executed", "native_action_submitted"):
            self.assertEqual(kinds.count(kind), 3, kind)
        observed = [e["payload"]["policy_input_sha256"] for e in events if e["kind"] == "observation"]
        self.assertEqual(observed, [e["payload"]["sha256"] for e in events if e["kind"] == "policy_input"])
        executed = [e["payload"]["sha256"] for e in events if e["kind"] == "action_executed"]
        self.assertEqual(executed, [e["payload"]["sha256"] for e in events if e["kind"] == "native_step_completed"])
        self.assertNotIn("native_outcome", kinds)
        self.assertEqual(json.loads((oeh / "evidence/native_result").read_text())["policy_name"],
                         "oeh_policy.robotwin_entry")
        run = next(row["run_id"] for row in report["attempts"] if row["condition"] == "openwam_oeh_fast")
        self.assertTrue(next((host.robotwin / "eval_result/stack_bowls_two/oeh_policy.robotwin_entry/demo_clean"
                              / run).rglob("_result.txt")))
        # The OEH runtime directory is the run id as well, and its sealed record is attached.
        seal = json.loads((oeh / "evidence/oeh_runtime_seal").read_text())
        self.assertIn("events.jsonl", seal["files"])
        self.assertTrue(any(path.name.startswith(run + "-") for path in (self.base / "fast.frozen-runtime").iterdir()))
        servers = [json.loads((attempt / "evidence/runtime_config_policy").read_text())["constructor_args"]
                   for attempt in (direct, oeh)]
        self.assertEqual({key: value for key, value in servers[0].items() if key not in ("host", "port")},
                         {key: value for key, value in servers[1].items() if key not in ("host", "port")})

    @pytest.mark.slow  # a second real-kernel direct-vs-fast campaign; the pair test above stays in the fast set
    def test_conditions_the_expert_check_moved_to_the_same_seed_are_one_matched_pair(self):
        host = self.host(unstable=(100000, 100001))
        fast = self.oeh(host)
        report, _ = self.run_campaign(
            host, {"openwam_direct": fx.condition(host, "openwam_direct"),
                   "openwam_oeh_fast": fx.condition(host, "oeh", policy_config=fast)},
            comparisons=[{"id": "direct_vs_oeh_fast", "left": "openwam_direct", "right": "openwam_oeh_fast",
                          "match_on": MATCH, "require_equal": REQUIRE}])
        statuses = {row["condition"]: (row["status"], row["native"]["actual_layout"]) for row in report["attempts"]}
        self.assertEqual(statuses, {"openwam_direct": ("completed", "100002"),
                                    "openwam_oeh_fast": ("completed", "100002")})
        pair = report["matched_comparisons"]["0"]["direct_vs_oeh_fast"]
        self.assertEqual((pair["status"], pair["actual_layout"]), ("matched", "100002"), pair)

    @pytest.mark.slow  # a three-condition real-kernel campaign with a scripted Codex, 20 native steps
    def test_hybrid_escalates_and_returns_to_fast_through_the_pinned_loop(self):
        """Condition 3 is condition 2's launch with the frozen hybrid config and the Codex login directory.

        20 native steps (the fake task succeeds after the 20th). At RoboTwin's 250/15 Hz a 0.59 s review
        escalates at native step 10; the scripted Codex answers a 4-row left-arm move_relative, served one
        row per official eval() call; the fast VLA path drives again from step 14.
        """
        from libero_world import scripted_codex
        host = self.host(success_after=20)
        fast = self.oeh(host)
        providers, home = scripted_codex(self.base, [{"mode": "move_relative", "phase": "grasp", "target": "bowl",
                                                      "execute_steps": 4, "arm": "left", "delta_xyz": [0, 0, 0.01]}])
        hybrid = self.oeh(host, "hybrid", mode="hybrid", providers=providers,
                          escalation={"review_period_s": 0.59, "cooldown_s": 0.3, "stall_window_s": 100})
        comparisons = [{"id": "direct_vs_oeh_fast", "left": "openwam_direct", "right": "openwam_oeh_fast",
                        "match_on": MATCH, "require_equal": REQUIRE},
                       {"id": "oeh_fast_vs_oeh_hybrid", "left": "openwam_oeh_fast", "right": "openwam_oeh_hybrid",
                        "match_on": MATCH, "require_equal": REQUIRE + ["policy.kind", "policy.endpoint"]}]
        with patch.dict(os.environ, {"OEH_CODEX_HOME": str(home)}):  # the campaign's quota gate probes this login
            report, root = self.run_campaign(
                host, {"openwam_direct": fx.condition(host, "openwam_direct"),
                       "openwam_oeh_fast": fx.condition(host, "oeh", policy_config=fast),
                       "openwam_oeh_hybrid": fx.condition(host, "oeh", policy_config=hybrid, gpt=True, codex_home=home)},
                comparisons=comparisons)
        for row in report["attempts"]:
            log = (self.attempt(root, row) / "evidence/runner_log").read_text()
            self.assertEqual(row["status"], "completed", (row["condition"], row["status_reason"], log[-3000:]))
            self.assertIs(row["native"]["success"], True)
        pairs = report["matched_comparisons"]["0"]
        self.assertEqual(pairs["direct_vs_oeh_fast"]["status"], "matched", pairs)
        self.assertIs(pairs["direct_vs_oeh_fast"]["action_parity_exact"], True)
        self.assertEqual(pairs["direct_vs_oeh_fast"]["action_counts"], [20, 20])
        self.assertEqual(pairs["oeh_fast_vs_oeh_hybrid"]["status"], "matched", pairs)
        self.assertEqual(pairs["oeh_fast_vs_oeh_hybrid"]["action_counts"], [20, 20])
        self.assertIs(pairs["oeh_fast_vs_oeh_hybrid"]["action_parity_exact"], False)  # the slow rows differ
        row = next(row for row in report["attempts"] if row["condition"] == "openwam_oeh_hybrid")
        attempt = self.attempt(root, row)
        events = rows(attempt / "evidence/policy_events")
        kinds = [event["kind"] for event in events]
        payloads = lambda kind: [event["payload"] for event in events if event["kind"] == kind]
        self.assertEqual([(e["reason"], e["native_step"]) for e in payloads("escalation")], [("periodic_review", 10)])
        self.assertEqual(len(payloads("return_to_fast")), 1)
        gpt = [call for call in payloads("model_call") if call.get("model_id") == "gpt-6-sol"]
        self.assertEqual(len(gpt), 1)
        self.assertEqual([usage["request_id"] for usage in payloads("usage")], [gpt[0]["request_id"]])
        self.assertEqual(payloads("usage")[0]["total_tokens"], 940)
        self.assertEqual((row["gpt_calls"], row["gpt_tokens"]), (1, 940))
        vla = [index for index, event in enumerate(events) if event["kind"] == "model_call"
               and event["payload"].get("method") == "vla_inference"]
        self.assertEqual(len(vla), 16)  # steps 0-9 and 14-19; rows 10-13 came from the primitive
        self.assertGreater(vla[-1], kinds.index("return_to_fast"))
        executed = [event["payload"]["action"] for event in events if event["kind"] == "action_executed"]
        self.assertEqual(len(executed), 20)
        self.assertEqual([round(action[2], 4) for action in executed[10:14]], [0.9025, 0.905, 0.9075, 0.91])
        # One native take_action per official eval() call, slow rows included, each after the previous receipt.
        native = json.loads((attempt / "evidence/native_result").read_text())
        self.assertEqual((native["eval_calls"], native["native_steps"], native["suc"]), (20, 20, 1))
        self.assertEqual(kinds.count("native_action_submitted"), 20)
        self.assertEqual([e["sha256"] for e in payloads("native_step_completed")],
                         [e["sha256"] for e in payloads("action_executed")])
        receipts = 0
        for event in rows(attempt / "evidence/oeh_runtime_events"):
            if event["kind"] == "oeh_receipt":
                receipts += 1
            elif event["kind"] == "native_action_authorized":
                self.assertEqual(event["payload"]["step"], receipts)
        summary = next(e["payload"] for e in rows(attempt / "events.jsonl") if e["kind"] == "evidence_summary")
        self.assertEqual((summary["oeh_admissions"], summary["oeh_receipts"], summary["executed_actions"]),
                         (20, 20, 20))
        # The slow brain saw the permitted policy data only.
        calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(len(calls), 1)
        prompt = calls[0]["prompt"]
        self.assertEqual(calls[0]["argv"].count("--image"), 3)
        for field in ('"left_ee_pose"', '"right_ee_joint_state"', '"left_gripper_command"', '"escalation"',
                      "cam_head", "cam_left_wrist", "cam_right_wrist", "Place the red bowl on top of the blue bowl."):
            self.assertIn(field, prompt)
        for secret in ("EVALUATOR_ONLY", "eval_success", "bowl1", "intrinsic_cv", "joint_action", "pointcloud",
                       "actual_seed", "_result.txt", "native-episode"):
            self.assertNotIn(secret, prompt)
        self.assertIsNone(re.search(r"(?<![\d.])100000(?![\d.])", prompt))  # the native seed
        self.assertNotIn("EVALUATOR_ONLY", (attempt / "evidence/policy_events").read_text())
        # The Codex login directory reached the hybrid's RoboTwin client only, never a server or another client.
        preflight = payloads("brain_preflight")
        self.assertEqual([item["login_env"] for item in preflight], ["OEH_CODEX_HOME"])
        for other in report["attempts"]:
            spec = json.loads((self.attempt(root, other) / "evidence/robotwin_launch").read_text())
            server_env = json.loads((self.attempt(root, other) / "fake-server-env.json").read_text())
            self.assertIsNone(server_env["OEH_CODEX_HOME"], other["condition"])
            self.assertIn("OEH_CODEX_HOME", spec["server"]["unset"])
            if other["condition"] == "openwam_oeh_hybrid":
                self.assertEqual(spec["client"]["environment"]["OEH_CODEX_HOME"], str(home.resolve()))
            else:
                self.assertIn("OEH_CODEX_HOME", spec["client"]["unset"])
                self.assertNotIn("OEH_CODEX_HOME", spec["client"]["environment"])
        quota = [e["payload"] for e in rows(attempt / "events.jsonl") if e["kind"] == "codex_quota"]
        self.assertEqual([(item["phase"], item["ok"]) for item in quota], [("before", True), ("after", True)])

    def test_leftovers_named_after_the_same_execution_refuse_it(self):
        host = self.host()
        fast = self.oeh(host)
        attempt_id = "oeheval-stack_bowls_two-0-openwam_oeh_fast"
        run = attempt_id + ".r0badc0de"
        native = host.robotwin / "eval_result/stack_bowls_two/oeh_policy.robotwin_entry/demo_clean" / run
        native.mkdir(parents=True)
        with patch.object(campaign_module, "_execution_id", lambda attempt: run):
            report, _ = self.run_campaign(host, {"openwam_oeh_fast": fx.condition(host, "oeh", policy_config=fast)})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn(f"native output for execution {run} already exists: {native}", row["status_reason"])
        native.rmdir()
        output = (self.base / "second" / "attempts" / attempt_id).resolve()
        runtime = (self.base.resolve() / "fast.frozen-runtime" /
                   f"{run}-{hashlib.sha256(str(output).encode()).hexdigest()[:12]}")
        runtime.mkdir(parents=True)
        with patch.object(campaign_module, "_execution_id", lambda attempt: run):
            report, _ = self.run_campaign(host, {"openwam_oeh_fast": fx.condition(host, "oeh", policy_config=fast)},
                                          name="second")
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn(f"already exists: {runtime}", row["status_reason"])

    def test_runtime_config_mismatch_refuses_before_the_policy_runs(self):
        host = self.host(step_limit=7)  # the task env ignores _eval_step_limit.yml
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("step_lim: ran 7, frozen 900", row["status_reason"])
        kinds = [event["kind"] for event in rows(self.attempt(root, row) / "evidence/policy_events")]
        self.assertNotIn("observation", kinds)

    def test_symlinked_openwam_configs_are_compared_resolved(self):
        host = self.host()
        configs = host.openwam / "configs"
        configs.rename(host.base / "openwam-configs")
        configs.symlink_to(host.base / "openwam-configs", target_is_directory=True)
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        server = json.loads((self.attempt(root, row) / "evidence/runtime_config_policy").read_text())
        self.assertEqual(server["constructor_args"]["deploy_config"], str(host.base / "openwam-configs/deploy.yaml"))

    def test_server_config_mismatch_refuses_before_loading_weights(self):
        host = self.host()
        original = robotwin.RoboTwinScenario.expected_policy_runtime

        def drifted(scenario, plan):
            return {**original(scenario, plan), "device": "cuda:1"}

        with patch.object(robotwin.RoboTwinScenario, "expected_policy_runtime", drifted):
            report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("device: ran 'cuda:0', frozen 'cuda:1'", row["status_reason"])
        attempt = self.attempt(root, row)
        self.assertFalse((attempt / "fake-server-env.json").exists())  # refused before build_server_from_config ran
        self.assertIn("effective OpenWAM server config differs", (attempt / "evidence/policy_server_log").read_text())
        kinds = [event["kind"] for event in rows(attempt / "events.jsonl")]
        self.assertNotIn("observation", kinds)

    def test_a_pinned_file_edited_after_the_freeze_refuses_the_attempt(self):
        host = self.host()
        original = robotwin.RoboTwinScenario.launch

        def edit_then_launch(scenario, plan, run_id, sidecar):
            base_task = host.robotwin / "envs/_base_task.py"
            base_task.write_text(base_task.read_text().replace("SUCCESS_AFTER = 3", "SUCCESS_AFTER = 1"))
            return original(scenario, plan, run_id, sidecar)

        with patch.object(robotwin.RoboTwinScenario, "launch", edit_then_launch):
            report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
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
            report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertTrue(row["native"]["valid"])
        self.assertIn("simulator step records differ from the native step count", row["status_reason"])
        self.assertIn("simulator steps differ from the recorded action_proposed actions", row["status_reason"])

    def test_a_seed_the_expert_check_rejects_is_skipped_and_the_kept_seed_judged(self):
        host = self.host(unstable=(100000,))
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertEqual((row["native"]["success"], row["native"]["actual_layout"]), (True, "100001"))
        native = json.loads((self.attempt(root, row) / "evidence/native_result").read_text())
        self.assertEqual(native["setup_calls"], [{"seed": 100000, "outcome": "failed", "error": "UnStableError"},
                                                 {"seed": 100001, "outcome": "completed"},
                                                 {"seed": 100001, "outcome": "completed"}])
        self.assertEqual((native["actual_seed"], native["requested_seed_start"]), (100001, 100000))

    def test_failed_episode_runs_to_the_step_limit_and_is_judged_fail(self):
        host = self.host(success_after=None, eval_step_limits={"stack_bowls_two": 4})
        report, root = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")},
                                         panel_edit=lambda case: case.update(native_step_limit=4))
        row = report["attempts"][0]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], False)
        self.assertEqual((self.attempt(root, row) / "evidence/native_result_txt").read_text().split("\n")[-1], "0.0")
        self.assertEqual(json.loads((self.attempt(root, row) / "evidence/native_result").read_text())["native_steps"], 4)

    def test_native_result_without_policy_evidence_is_invalid_evidence(self):
        host = self.host()
        real = campaign_module._run_command

        def drop_sidecar(command, *, cwd, env, timeout, log_path):
            result = real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            Path(env["OEH_EVAL_EVENTS"]).unlink()
            return result

        with patch.object(campaign_module, "_run_command", side_effect=drop_sidecar):
            report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "invalid_evidence")
        self.assertTrue(row["native"]["valid"])
        self.assertIn("missing required evidence: initial_observation", row["status_reason"])

    def test_one_failing_condition_keeps_the_others(self):
        host = self.host()
        broken = fx.condition(host, "oeh", policy_config=self.base / "missing.frozen.json")
        report, _ = self.run_campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct"),
                                             "openwam_oeh_fast": broken})
        statuses = {row["condition"]: row["status"] for row in report["attempts"]}
        self.assertEqual(statuses, {"openwam_direct": "completed", "openwam_oeh_fast": "preflight_failed"})

    def test_wall_clock_limit_stops_both_processes(self):
        host = self.host(success_after=None, step_seconds=0.05)  # 900 steps would take 45 s
        condition = fx.condition(host, "openwam_direct")
        # 5 s: the server is ready and the client stepping within about a second, so the limit still cuts a
        # running episode with both processes up (the readiness budget must stay below the wall).
        condition["budgets"].update(wall_seconds=5, server_ready_seconds=4)
        report, root = self.run_campaign(host, {"openwam_direct": condition})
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
        report, root = self.run_campaign(host, {"openwam_direct": condition})
        row = report["attempts"][0]
        self.assertEqual(row["status"], "aborted")
        self.assertIn("runner exited 3", row["status_reason"])
        launcher = json.loads((self.attempt(root, row) / "evidence/launcher_report").read_text())
        self.assertIn("exited 1 before it was ready", launcher["server"]["failure"])
        self.assertIn("fixture: no GPU", (self.attempt(root, row) / "evidence/policy_server_log").read_text())


class ClientRefusalTest(unittest.TestCase):
    def test_client_refuses_to_run_more_than_one_native_episode(self):
        with tempfile.TemporaryDirectory() as temp:
            events = Path(temp) / "policy-events.jsonl"
            environment = {"OEH_EVAL_EVENTS": str(events), "ROBOTWIN_TEST_NUM": "100",
                           runtime_config.EXPECTED_ENV: json.dumps({"test_num": 1})}
            with patch.dict(os.environ, environment), self.assertRaises(SystemExit) as stopped:
                robotwin_client.run(robotwin_client.OFFICIAL_POLICY, wrapper_path=Path(temp) / "unused.py", direct=True)
            self.assertEqual(stopped.exception.code, 2)
            report = json.loads((Path(temp) / runtime_config.ENV_FILE).read_text())
            self.assertIn("ROBOTWIN_TEST_NUM=1", report["refused"])
            self.assertFalse(events.exists())  # nothing ran, so no policy evidence either


class RuntimeConfigTest(unittest.TestCase):
    def test_robotwin_reports_are_recomputed_and_refusals_are_differences(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            argv = ["--ckpt-dir", "/ckpt", "--ckpt-name", "w.safetensors", "--port", "1"]
            parsed = {"config": None, "ckpt_dir": "/ckpt", "ckpt_name": "w.safetensors", "device": None,
                      "host": None, "port": 1, **robotwin.SERVER_DEFAULTS}
            with patch.dict(os.environ, {"OEH_EVAL_EVENTS": str(directory / "policy-events.jsonl")}):
                runtime_config.report_robotwin_refusal("bad config", {"step_lim": 900})
                runtime_config.report_openwam_server(argv, parsed, {"device": "cuda:0"}, ckpt_dir="/ckpt",
                                                     device="cuda:0", ckpt_name="w.safetensors")
            effective, missing, differences = runtime_config.load(
                directory, {"step_lim": 900}, {"ckpt_dir": "/other", "ckpt_name": "w.safetensors",
                                               "server_args": robotwin.SERVER_DEFAULTS})
            self.assertEqual(missing, [])
            self.assertIn("effective runtime config differs: entry point refused to start: bad config", differences)
            self.assertIn("effective runtime config differs: ckpt_dir: ran '/ckpt', frozen '/other'", differences)
            self.assertEqual(len(differences), 2)
            self.assertEqual((effective["openwam"]["ckpt_name"], effective["openwam"]["device"]),
                             ("w.safetensors", "cuda:0"))
            self.assertNotIn("port", effective["openwam"])
            report = json.loads((directory / runtime_config.ENV_FILE).read_text())
            report.update(refused=None, effective={"step_lim": 7}, differences=[])
            (directory / runtime_config.ENV_FILE).write_text(json.dumps(report))
            _, _, differences = runtime_config.load(directory, {"step_lim": 900})
            self.assertEqual(differences, ["effective runtime config differs: step_lim: ran 7, frozen 900"])

    def test_pairs_compare_robotwin_client_reports_except_the_policy_route(self):
        left = {"openwam_client": {"state_dim": 20}, "step_lim": 900, "policy_name": "openwam2robotwin_interface",
                "ckpt_setting": "a.r00000000", "policy_module": {"name": "openwam2robotwin_interface"},
                "policy_module_file": "/OpenWAM/benchmarks/robotwin/openwam2robotwin_interface.py"}
        right = {**left, "policy_name": "oeh_policy.robotwin_entry", "ckpt_setting": "b.r11111111",
                 "policy_module": {"name": "oeh_policy.robotwin_entry"},
                 "policy_module_file": "/oeh/python/oeh-policy/oeh_policy/robotwin_entry.py"}
        views = []
        for view in (left, right):
            with tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                (directory / runtime_config.ENV_FILE).write_text(json.dumps({
                    "schema": runtime_config.SCHEMA, "entry": runtime_config.ROBOTWIN_CLIENT_ENTRY,
                    "effective": view, "expected": {}, "differences": []}))
                views.append(runtime_config.load(directory, {"step_lim": 900})[0]["robotwin_client"])
        self.assertEqual(runtime_config.robotwin_client_differences(*views), [])
        views[1] = {**views[1], "openwam_client": {"state_dim": 14}}
        self.assertEqual([item["field"] for item in runtime_config.robotwin_client_differences(*views)],
                         ["robotwin_client.openwam_client"])


class CanonicalObservationTest(unittest.TestCase):
    """One native observation is recorded, and bound to the OEH policy input, identically in every condition,
    whatever containers the simulator used (RoboTwin 0aeea2d: endposes are Python lists of floats from
    `_trans_endpose`, grippers Python or numpy floats from `set_gripper`'s np.clip, RGB uint8 views)."""

    def native(self, pose, grip, rgb):
        return {"observation": {name: {"rgb": rgb(index), "depth": [[0.0]], "intrinsic_cv": [[1.0]]}
                                for index, name in enumerate(("head_camera", "left_camera", "right_camera"))},
                "endpose": {"left_endpose": pose([-0.2915, -0.1, 0.9, 1.0, 0.0, 0.0, 0.0]), "left_gripper": grip(1.0),
                            "right_endpose": pose([0.3, -0.1, 0.9, 0.70710677, 0.0, 0.0, 0.70710677]),
                            "right_gripper": grip(0.3)},
                "joint_action": {"vector": [0.0] * 14}, "evaluator_only": {"layout_id": "EVALUATOR_ONLY_LAYOUT"}}

    def test_list_float64_float32_and_view_inputs_record_the_same_observation(self):
        import numpy as np
        from oeh_eval import robotwin_evidence

        def rgba(index):
            return (np.arange(6 * 5 * 4).reshape(6, 5, 4) * (index + 3) % 256).astype(np.uint8)

        variants = {
            "python lists and floats": (list, float, lambda i: rgba(i)[:, :, :3]),
            "float64 arrays and numpy scalars": (lambda v: np.asarray(v, np.float64), np.float64,
                                                 lambda i: np.ascontiguousarray(rgba(i)[:, :, :3])),
            "float32 arrays and scalars": (lambda v: np.asarray(v, np.float32), np.float32,
                                           lambda i: rgba(i)[:, :, :3].copy()),
            "one-element gripper lists": (tuple, lambda v: [v], lambda i: rgba(i)[:, :, :3]),
        }
        recorded = {}
        with tempfile.TemporaryDirectory() as temp:
            for index, (label, (pose, grip, rgb)) in enumerate(variants.items()):
                log = robotwin_evidence.EvidenceLog(Path(temp) / str(index) / "policy-events.jsonl")
                observation = self.native(pose, grip, rgb)
                projected = robotwin_evidence.project(observation, "Place the red bowl on top of the blue bowl.")
                recorded[label] = log.observation(projected, native_step=0, bind_policy_input=True)
                row = rows(log.path)[0]["payload"]
                self.assertEqual(row["fields"], ["instruction", "state", "vision"])
                self.assertNotIn("EVALUATOR_ONLY", json.dumps(row))
                self.assertEqual(row["descriptor"]["state"]["left_gripper"]["dtype"], "float32")
        self.assertEqual(len(set(recorded.values())), 1, recorded)
        # The OEH conditions bind the same bytes: the runtime's policy_input digest of its own projection.
        if HAS_OEH_POLICY:
            from oeh_policy.contracts import observation_digest
            from oeh_policy.robotwin import RoboTwinContract
            for label, (pose, grip, rgb) in variants.items():
                policy = RoboTwinContract().project_observation(
                    {"native": self.native(pose, grip, rgb),
                     "instruction": "Place the red bowl on top of the blue bowl."})
                self.assertEqual(observation_digest(policy), recorded[label][1], label)
        with self.assertRaisesRegex(ValueError, "uint8 RGB"):  # never re-typed silently
            robotwin_evidence.project(self.native(list, float, lambda i: rgba(i)[:, :, :3].tolist()), "task")


class ExecutionModulesTest(unittest.TestCase):
    def test_campaign_identity_hashes_the_attempt_execution_path_only(self):
        with tempfile.TemporaryDirectory() as temp:
            host = fx.build(Path(temp))
            path = fx.campaign(host, {"openwam_direct": fx.condition(host, "openwam_direct")}, Path(temp) / "c.json")
            with patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", host.commit):
                package = Path(robotwin.__file__).parent  # oeh_eval; bench_common/ is under it
                frozen = load_config(path).freeze_shared()["files_sha256"]
                hashed = {str(Path(item).relative_to(package)) for item in frozen if Path(item).is_relative_to(package)}
        self.assertEqual(hashed, {f"{name}.py" for name in robotwin.EXECUTION_MODULES})
        self.assertLessEqual(set(robotwin_client.EVALUATOR_MODULES), hashed)
        self.assertFalse({"report.py", "tables.py", "figures.py", "matrix.py", "matrix_emit.py"} & hashed)



class InstructionSeedTest(unittest.TestCase):
    """RoboTwin draws the instruction wording from Python's unseeded `random`: each condition of a case got another
    instruction on the pod (2026-09-25). The evaluator seeds the pinned generator per task and native seed."""

    def test_the_same_task_and_seed_give_the_same_instruction_whatever_the_process_state(self):
        import random
        from oeh_eval.robotwin_client import seeded_descriptions

        def describe(task_name, episodes, max_descriptions):  # draws as the pinned generator does
            templates = ["Stack {A} on {B}.", "Put {A} onto {B}.", "Place {A} over {B}.", "Set {A} on {B}."]
            random.shuffle(templates)
            return [{"unseen": [random.choice(templates)]}]

        seen = []
        for process_state in (1, 2, 3):  # a different interpreter state in each condition's process
            random.seed(process_state)
            seen.append(seeded_descriptions(describe, lambda: 100000)("stack_bowls_two", [{}], 1))
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[1], seen[2])
        others = {json.dumps(seeded_descriptions(describe, lambda seed=seed: seed)("stack_bowls_two", [{}], 1))
                  for seed in range(100000, 100008)}
        self.assertGreater(len(others), 1)  # the seed still decides the draw, as the official loop's own would


if __name__ == "__main__":
    unittest.main()
