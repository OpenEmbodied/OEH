"""The benchmark registry (oeh_eval.benchmarks) and everything that must agree with it.

The registry is the one list of benchmarks; the policy package keeps a mirror it can read without the evaluator
(oeh_policy.profiles: aliases, embodiment membership, the review benchmarks) and the pod scripts keep their own
variables. These tests hold all of them to the registry, so adding a benchmark fails here until every place knows it
(docs/benchmark-adapters/README.md, the checklist).
"""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval import bench, benchmarks, panel, tables
from oeh_eval.benchmarks import POLICY_ENV, REGISTRY, Benchmark, Environment, names, normalize, reviewable
from oeh_eval.registry import adapter_class
from oeh_policy import action_space, profiles

OPS = Path(__file__).resolve().parents[1] / "ops"


def wired() -> list[Benchmark]:
    return [item for item in REGISTRY.values() if item.status == "wired"]


class RegistryTest(unittest.TestCase):
    def test_names_aliases_and_normalization(self):
        self.assertEqual(names(), tuple(REGISTRY))
        for name, item in REGISTRY.items():
            self.assertEqual(item.name, name)
            for spelling in (name, name.upper(), f" {name} ", *item.aliases):
                self.assertEqual(normalize(spelling), name)
        with self.assertRaises(ValueError):
            normalize("robocasa")
        with self.assertRaises(ValueError):
            normalize("")

    def test_environments_say_who_builds_them(self):
        with self.assertRaises(ValueError):
            Environment(variable="X_PY", path="envs/x", python="3.10", manager="uv", installer="x.sh",
                        boundary_modules=())  # uv without a requirement set
        with self.assertRaises(ValueError):
            Environment(variable="X_PY", path="envs/x", python="3.10", manager="pip", installer="x.sh",
                        boundary_modules=())


class PolicyMirrorTest(unittest.TestCase):
    """oeh_policy.profiles is the registry's policy-side mirror (the policy package never imports oeh_eval)."""

    def test_aliases_agree(self):
        self.assertEqual(profiles.BENCHMARK_ALIASES, benchmarks.ALIASES)
        for name, item in REGISTRY.items():
            for spelling in (name, *item.aliases):
                self.assertEqual(profiles.normalize_benchmark(spelling), name)

    def test_every_benchmark_has_its_embodiment(self):
        for name, item in REGISTRY.items():
            self.assertEqual(profiles.profile_for(name).name, item.embodiment, name)
        for profile in profiles.PROFILES.values():
            self.assertEqual(set(profile.benchmarks), set(benchmarks.with_embodiment(profile.name)), profile.name)

    def test_review_benchmarks_agree_and_each_has_its_space(self):
        self.assertEqual(profiles.REVIEW_BENCHMARKS, reviewable())
        for name in reviewable():
            item = REGISTRY[name]
            self.assertEqual(item.status, "wired", name)
            space = action_space.SPACES.get(item.action_space)
            self.assertIsNotNone(space, f"{name}: review needs its action space {item.action_space!r}")
            self.assertEqual(space.arms, profiles.PROFILES[item.embodiment].arms, name)


class EvaluatorListsTest(unittest.TestCase):
    def test_panel_and_tables_list_the_registry(self):
        self.assertEqual(panel.BENCHMARKS, names())
        self.assertEqual(tuple(tables.BENCHMARKS), names())
        self.assertEqual({name: item.title for name, item in REGISTRY.items()}, tables.BENCHMARKS)
        self.assertEqual(tables.SCORED, {name for name, item in REGISTRY.items() if item.scored})
        self.assertEqual(set(tables.DETERMINISM), set(names()))

    def test_wired_adapters_load_and_pending_ones_refuse(self):
        for item in REGISTRY.values():
            if item.status == "wired":
                cls = adapter_class(item.name)
                self.assertEqual(f"{cls.__module__}:{cls.__name__}", item.adapter)
            else:
                with self.assertRaisesRegex(ValueError, "not wired yet"):
                    adapter_class(item.name)
        pending = Benchmark(**{**REGISTRY["libero"].__dict__, "name": "libero", "status": "adapter_pending"})
        with patch.dict(REGISTRY, {"libero": pending}):
            with self.assertRaisesRegex(ValueError, "not wired yet"):
                adapter_class("libero")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            adapter_class("libero-plus")  # configs carry registered ids, never an alias


class PodFilesTest(unittest.TestCase):
    """What a wired benchmark's environment needs on the pod exists in ops/."""

    def test_installers_pins_and_requirement_sets_exist(self):
        pins = (OPS / "pod" / "pins.env").read_text(encoding="utf-8")
        for env in [POLICY_ENV] + [item.sim_env for item in wired()]:
            self.assertTrue((OPS / "pod" / env.installer).is_file(), env.installer)
            if env.manager == "uv":
                requirements = OPS / "envs" / env.requirements
                self.assertTrue(requirements.is_file(), requirements)
                for line in requirements.read_text(encoding="utf-8").splitlines():
                    line = line.split("#", 1)[0].strip()
                    if line and not line.startswith("-"):
                        self.assertTrue("==" in line or " @ " in line, f"{requirements.name}: unpinned {line!r}")
        for item in wired():
            for variable in item.pins.values():
                self.assertRegex(pins, rf"(?m)^{variable}=\S+", f"{item.name}: {variable} missing from pins.env")

    @unittest.skipIf(sys.platform == "win32", "env.sh is a bash script")
    def test_env_sh_interpreters_are_the_registry_paths(self):
        variables = [POLICY_ENV.variable] + [item.sim_env.variable for item in wired()]
        script = f"source {OPS / 'pod' / 'env.sh'} >/dev/null && " + " && ".join(f'echo "${v}"' for v in variables)
        # env.sh creates its state, log, download and result directories under the campaign root, so the root has
        # to be somewhere this user may write.
        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                    env={**os.environ, "OEH_CAMPAIGN_ROOT": root})
        self.assertEqual(result.returncode, 0, result.stderr)
        found = dict(zip(variables, result.stdout.split()))
        for env in [POLICY_ENV] + [item.sim_env for item in wired()]:
            self.assertEqual(found[env.variable], f"{root}/{env.path}/bin/python", env.variable)


class BenchCommandTest(unittest.TestCase):
    def run_bench(self, *argv):
        parser = argparse.ArgumentParser(prog="oeh-eval")
        bench.add_parser(parser.add_subparsers(dest="command", required=True))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = bench.main(parser.parse_args(["bench", *argv]))
        return code, out.getvalue(), err.getvalue()

    def test_list_and_show(self):
        code, out, _ = self.run_bench("list")
        self.assertEqual(code, 0)
        for name in names():
            self.assertRegex(out, rf"(?m)^{name}\s")
        code, out, _ = self.run_bench("show", "libero-plus", "--campaign-root", "/r")
        data = json.loads(out)
        self.assertEqual((code, data["name"], data["sim_env"]["interpreter"]),
                         (0, "libero_plus", "/r/envs/libero-plus/bin/python"))
        self.assertEqual(data["policy_env"]["interpreter"], f"/r/{POLICY_ENV.path}/bin/python")
        code, _, err = self.run_bench("show", "robocasa")
        self.assertEqual(code, 1)
        self.assertIn("unknown benchmark", err)

    def test_env_prints_the_uv_commands_or_names_the_installer(self):
        code, out, _ = self.run_bench("env", "robotwin", "--campaign-root", "/r")
        self.assertEqual(code, 0)
        self.assertIn("conda", out)
        self.assertIn("20_robotwin.sh", out)
        uv = Environment(variable="X_PY", path="envs/x", python="3.10", manager="uv", installer="99_x.sh",
                         boundary_modules=("json",), requirements="x.txt")
        commands = bench.env_commands(uv, Path("/r"), "uv")
        self.assertEqual(commands[0], ["uv", "venv", "--python", "3.10", "/r/envs/x"])
        self.assertEqual(commands[1][:5], ["uv", "pip", "install", "--python", "/r/envs/x/bin/python"])
        self.assertEqual(commands[1][-2:], ["-r", str(bench.ENVS / "x.txt")])
        with self.assertRaisesRegex(ValueError, "not by oeh-eval"):
            bench.env_commands(REGISTRY["robotwin"].sim_env, Path("/r"))

    def test_check_imports_the_boundary_in_the_named_interpreter(self):
        good = Environment(variable="X_PY", path="envs/x", python="3.10", manager="conda", installer="x.sh",
                           boundary_modules=("json", "oeh_eval.benchmarks"))
        result = bench.check_imports(good, Path(sys.executable))
        self.assertTrue(result["ok"], result)
        bad = Environment(variable="X_PY", path="envs/x", python="3.10", manager="conda", installer="x.sh",
                          boundary_modules=("json", "oeh_no_such_module"))
        result = bench.check_imports(bad, Path(sys.executable))
        self.assertFalse(result["ok"])
        self.assertIn("ModuleNotFoundError", result["modules"]["oeh_no_such_module"])
