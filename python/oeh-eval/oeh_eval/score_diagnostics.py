"""Passive RoboDojo score diagnostics; NEVER a policy observation provider.

Wrap actual predicate evaluations (no second evaluation of stateful predicates).
Logs retain the active stage, observed predicate results, query counts, and native
failure transitions. Install in the simulator process only, before task imports.
"""
from __future__ import annotations

import copy
import functools
import json
import os
from pathlib import Path
import time


def _plain(value):
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def instrument(cls, directory):
    if getattr(cls, "_oeh_diagnostics_installed", False):
        return
    cls._oeh_diagnostics_installed = True
    original_check, original_step = cls.check_once, cls.step
    original_failed = cls._mark_env_failed
    original_reward = getattr(cls, "get_reward", None)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"score-diagnostics-{os.getpid()}.jsonl"

    def write(row):
        # Diagnostics failures are visible in a sibling file, never change rewards.
        try:
            with output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_plain(row), allow_nan=False)+"\n")
        except Exception as exc:
            try:
                (directory / "diagnostics-error.txt").write_text(type(exc).__name__+": "+str(exc), encoding="utf-8")
            except OSError:
                pass

    @functools.wraps(original_check)
    def check(self, check, env_idx, *args, **kwargs):
        depth = getattr(self, "_oeh_check_depth", 0)
        self._oeh_check_depth = depth+1
        try:
            result = original_check(self, check, env_idx, *args, **kwargs)
            if hasattr(self, "_oeh_predicates"):
                self._oeh_predicates.append({"env_idx": env_idx, "depth": depth,
                    "check": copy.deepcopy(_plain(check)), "result": _plain(result)})
            return result
        finally:
            self._oeh_check_depth = depth

    @functools.wraps(original_failed)
    def failed(self, env_idx):
        write({"kind": "native_failed", "step": getattr(self, "_oeh_step", 0), "env_idx": env_idx,
               "queries": self.query_list[env_idx], "remaining_checks": self.check_list[env_idx]})
        return original_failed(self, env_idx)

    @functools.wraps(original_step)
    def step(self, *args, **kwargs):
        self._oeh_step = getattr(self, "_oeh_step", 0)+1
        self._oeh_predicates = []
        before = copy.deepcopy(_plain(self.check_list))
        result = original_step(self, *args, **kwargs)
        write({"schema": "oeh.robodojo.score-diagnostics.v1", "kind": "score_step", "step": self._oeh_step,
               "step_basis": "reward_manager.step calls; not assumed identical to policy control steps",
               "monotonic_ns": time.monotonic_ns(), "active_before": [checks[0] if checks else None for checks in before],
               "remaining_before": list(map(len, before)), "remaining_after": list(map(len, self.check_list)),
               "queries": self.query_list, "native_viable": self.env.success,
               "evaluations": self._oeh_predicates})
        return result

    cls.check_once, cls.step, cls._mark_env_failed = check, step, failed
    if original_reward is not None:
        @functools.wraps(original_reward)
        def reward(self, *args, **kwargs):
            self._oeh_predicates = []
            result = original_reward(self, *args, **kwargs)
            write({"kind": "native_reward", "step": getattr(self, "_oeh_step", 0),
                   "reward": result, "remaining_checks": self.check_list,
                   "queries": self.query_list, "evaluations": self._oeh_predicates})
            return result
        cls.get_reward = reward


def install_import_hook(directory):
    import importlib.abc
    import importlib.machinery
    import sys

    name = "env.reward_manager.reward_manager"
    if name in sys.modules:
        instrument(sys.modules[name].RewardManager, directory)
        return

    class Loader(importlib.abc.Loader):
        def __init__(self, base):
            self.base = base
        def create_module(self, spec):
            return self.base.create_module(spec)
        def exec_module(self, module):
            self.base.exec_module(module)
            instrument(module.RewardManager, directory)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != name:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
            return spec
    sys.meta_path.insert(0, Finder())
