"""Every benchmark's compiled launch puts the plugin host on PYTHONPATH, once, and that path alone lets the review contract
import (B7b, the regression since E1 #121).

oeh_policy.contracts.validate_review reads the decision.transport registry, which imports oeh_plugins; each benchmark's
policy contract (libero_runtime, robotwin, robocasa365, robocasa_gr1, vlabench, ebench) calls it on a review config. The
pod venvs install oeh-policy without its dependencies and registry.applied exports the lock's PYTHONPATH in place of the
operator's, so the package must be in the lock: matrix_emit.campaign_launch_environment puts it first for every
benchmark. Each benchmark compiles one case of its committed review spec on its own fixture pod (the fixtures of its
review-spec tests), and

* its case config and its lock entry carry `<oeh root>/python/oeh-plugins` exactly once on PYTHONPATH, first;
* a fresh interpreter whose only source of `oeh_*` packages is that PYTHONPATH (its oeh-policy, oeh-plugins and oeh-sdk
  entries, mapped from the fixture pod's oeh root to this checkout) runs validate_review on the case's frozen review
  block without ModuleNotFoundError. `python -I` would drop PYTHONPATH itself, and `-S` the third-party packages
  (numpy); so the child keeps site-packages but a finder first on sys.meta_path resolves every top-level `oeh_*`
  import from the PYTHONPATH entries only, so an installed oeh-plugins (CI installs oeh-policy with its dependencies)
  or an editable finder cannot stand in for the lock.
"""
from __future__ import annotations

import functools
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from oeh_eval.benchmarks import REGISTRY
from oeh_eval.matrix import compile_matrix

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
PLUGIN_HOST = "oeh-plugins"
# What the child may import oeh_* packages from: the lock's entries for these (the review contract's own packages).
CONTRACT_PACKAGES = ("oeh-policy", "oeh-plugins", "oeh-sdk")


def _fixture(module: str, cls: str):
    """A review-spec test class of `module`, set up (its fixture pod), and how to tear it down."""
    import importlib
    test = getattr(importlib.import_module(module), cls)()
    test.setUp()
    return test


def _compiled(test, lock: dict) -> list[dict]:
    """Per case: its config's and its lock entry's launch_environment, the fixture's oeh root, the frozen review block."""
    out = []
    for case in lock["cases"]:
        data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
        review = case["policy_configs"].get("oeh_review")
        out.append({"case_id": case["case_id"], "config": data.get("launch_environment") or {},
                    "lock": lock["benchmarks"][case["benchmark"]]["launch_environment"],
                    "oeh": str(test.pod["oeh"]),
                    "review": json.loads(Path(review["path"]).read_text(encoding="utf-8"))["review"] if review else None})
    return out


def _robodojo(test) -> dict:
    case = next(case["case_id"] for case in test.pod["panel"]["benchmarks"]["robodojo"]["cases"]
                if case.get("role") == "pilot")
    return compile_matrix(test.spec, test.tmp / "plugin-host", roots=test.pod["roots"], state=test.pod["state"],
                          roles=["pilot"], case_ids=[case])


def _robotwin(test) -> dict:
    test.record()  # the kept-seed pre-pass's record the RoboTwin review compile reads
    return test.compile("plugin-host")


# benchmark -> (test module, its review compile TestCase, compile one or a few cases with it)
BUILDERS = {
    "robodojo": ("test_review_spec", "ReviewSpecPodTest", _robodojo),
    "libero": ("test_libero_review_spec", "LiberoCompileTest",
               lambda t: t.compile("plugin-host", roles=["dev"], case_ids=t.dev[:1])),
    "libero_plus": ("test_libero_plus_review", "ReviewCompileTest",
                    lambda t: compile_matrix(t.spec(), t.tmp / "plugin-host", roots=t.pod["roots"],
                                             benchmarks=["libero_plus"])),
    "libero_pro": ("test_libero_pro", "LiberoProCompileTest",
                   lambda t: t.compile("plugin-host", roles=["dev"], case_ids=t.dev[:1])),
    "robotwin": ("test_robotwin_review_spec", "ReviewCompileTest", _robotwin),
    "robocasa365": ("test_robocasa365_review_spec", "ReviewCompileTest", lambda t: t.compile("plugin-host")),
    "robocasa_gr1": ("test_robocasa_gr1_review_spec", "ReviewCompileTest", lambda t: t.compile("plugin-host")),
    "vlabench": ("test_vlabench_review_spec", "ReviewCompileTest", lambda t: t.compile("plugin-host")),
    "ebench": ("test_ebench_review_spec", "ReviewCompileTest", lambda t: t.compile("plugin-host")),
}


@functools.lru_cache(maxsize=None)
def compiled(name: str) -> tuple:
    module, cls, build = BUILDERS[name]
    test = _fixture(module, cls)
    try:
        lock = build(test)
        assert {case["benchmark"] for case in lock["cases"]} == {name}, lock["cases"]
        return tuple(_compiled(test, lock))
    finally:
        test.tearDown()
        test.doCleanups()


def test_the_launch_checks_cover_every_registered_benchmark():
    assert set(BUILDERS) == set(REGISTRY)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_benchmarks_launch_puts_the_plugin_host_on_pythonpath_once(name):
    cases = compiled(name)
    assert cases
    for case in cases:
        package = os.path.join(case["oeh"], "python", PLUGIN_HOST)
        parts = case["config"]["PYTHONPATH"].split(os.pathsep)
        assert parts.count(package) == 1 and parts[0] == package, (case["case_id"], parts)
        assert sum(PLUGIN_HOST in part for part in parts) == 1, (case["case_id"], parts)
        assert case["lock"] == case["config"], case["case_id"]


# The child: top-level oeh_* packages only from the PYTHONPATH it was given; then the frozen review block (stdin).
CHILD = r'''
import importlib.machinery, json, os, sys
LAUNCH = [part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part]

class OehFromLaunchPathOnly:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if path is not None or not name.startswith("oeh_"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, LAUNCH)
        if spec is None:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return spec

sys.meta_path.insert(0, OehFromLaunchPathOnly)
review = json.load(sys.stdin)
from oeh_policy.contracts import validate_review
try:
    validate_review(review)
except ModuleNotFoundError as exc:
    print(json.dumps({"missing": exc.name}))
    sys.exit(3)
print(json.dumps({"oeh_plugins": sys.modules["oeh_plugins"].__file__, "oeh_policy": sys.modules["oeh_policy"].__file__}))
'''


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_validate_review_imports_with_only_the_launch_pythonpath(name, tmp_path):
    cases = [case for case in compiled(name) if case["review"] is not None]
    assert cases, f"{name}: no case with a review condition"
    case = cases[0]
    prefix = os.path.join(case["oeh"], "python") + os.sep
    subset = [str(REPO / "python" / part[len(prefix):]) for part in case["config"]["PYTHONPATH"].split(os.pathsep)
              if part.startswith(prefix) and part[len(prefix):] in CONTRACT_PACKAGES]
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = os.pathsep.join(subset)
    process = subprocess.run([sys.executable, "-c", CHILD], input=json.dumps(case["review"]), env=env,
                             capture_output=True, text=True, cwd=str(tmp_path), timeout=120)
    assert process.returncode == 0, (subset, process.stdout, process.stderr[-2000:])
    found = json.loads(process.stdout.strip().splitlines()[-1])
    assert Path(found["oeh_plugins"]).resolve().is_relative_to((REPO / "python" / PLUGIN_HOST).resolve())
    assert Path(found["oeh_policy"]).resolve().is_relative_to((REPO / "python/oeh-policy").resolve())
