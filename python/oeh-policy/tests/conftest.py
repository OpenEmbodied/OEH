import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from oeh_policy.contracts import CAMERAS, file_digest

# Fixture copy (not the installed package) of robosuite 1.4.0 controllers/config/osc_pose.json,
# the file LIBERO's ControlEnv loads via load_controller_config(default_controller="OSC_POSE").
ROBOSUITE_FIXTURE = Path(__file__).with_name("fixtures") / "robosuite-1.4.0"


@pytest.fixture
def observation():
    return {"vision": {camera: {"color": np.zeros((12, 16, 3), np.uint8), "oracle": "SECRET"}
                       for camera in CAMERAS},
            "state": {"left_ee_pose": np.array([.2, .1, .5, 1, 0, 0, 0], np.float32),
                      "right_ee_pose": np.array([.2, -.1, .5, 1, 0, 0, 0], np.float32),
                      "left_ee_joint_state": np.array([.1], np.float32),
                      "right_ee_joint_state": np.array([.9], np.float32),
                      "native_success": "SECRET"},
            "instruction": "Put the objects away and return the arms.", "env_idx": 0,
            "native_success": "SECRET", "layout_id": "SECRET"}


@pytest.fixture
def config(tmp_path):
    identity = tmp_path / "fixture-identity"
    identity.write_text("synthetic fixture; no model weights")
    repo = Path(__file__).resolve().parents[3]
    return {"schema": "oeh.policy.v1", "mode": "fast", "embodiment": "dual_arm_ee16", "repository": str(repo),
            "kernel": os.environ.get("OEH_TEST_KERNEL", str(repo / "target/debug/oeh")),
            "output": str(tmp_path / "attempt"), "model_id": "synthetic-vla",
            "checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64,
            "identity_files": {str(identity): file_digest(identity)},
            "max_chunk_steps": 2, "native_step_limit": 50, "wall_seconds": 30,
            "decision_seconds": 10, "gripper_state_semantics": "previous_command",
            "data_kind": "synthetic", "action_limits": {"frame": "env_relative_world", "quaternion": "wxyz",
                "left_xyz_bounds": [[-1, 1]] * 3, "right_xyz_bounds": [[-1, 1]] * 3}}


class Backend:
    def __init__(self):
        self.updates = []
        self.resets = 0
        self.calls = 0

    def reset(self):
        self.resets += 1

    def update_obs(self, obs):
        self.updates.append(copy.deepcopy(obs))

    def get_action(self):
        self.calls += 1
        state = copy.deepcopy(self.updates[-1]["state"])
        state["left_ee_pose"][0] += .005
        return [copy.deepcopy(state), copy.deepcopy(state)]


@pytest.fixture
def backend():
    return Backend()


SCRIPTED_CODEX = r'''#!/usr/bin/env python3
import json, os, re, sys
if sys.argv[1:] == ["--version"]:  # the runtime's brain preflight checks the pinned Codex
    sys.exit(print("codex-cli 0.155.1"))
prompt = sys.stdin.read()
home = os.environ["CODEX_HOME"]
log = os.path.join(home, "calls.jsonl")
calls = sum(1 for _ in open(log)) if os.path.exists(log) else 0
with open(log, "a") as stream:
    stream.write(json.dumps({"argv": sys.argv[1:], "prompt": prompt}) + "\n")
decisions = json.load(open(os.path.join(home, "decisions.json")))
observation_id = re.search(r'"observation_id":"([a-f0-9]+)"', prompt)[1]
answer = {"tool": "robot_oeh_manipulate",
          "arguments": {"observation_id": observation_id, **decisions[min(calls, len(decisions) - 1)]}}
for event in ({"type": "thread.started", "thread_id": "fixture-thread"}, {"type": "turn.started"},
              {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": json.dumps(answer)}},
              {"type": "turn.completed", "usage": {"input_tokens": 900, "cached_input_tokens": 300,
               "output_tokens": 40, "reasoning_output_tokens": 25}}):
    print(json.dumps(event))
'''


@pytest.fixture
def scripted_codex(tmp_path, monkeypatch):
    """A `codex exec --json` stand-in answering each call with the next scripted intent."""
    def make(decisions):
        home = tmp_path / "codex_home"
        home.mkdir()
        (home / "decisions.json").write_text(json.dumps(decisions))
        program = tmp_path / "codex"
        program.write_text(SCRIPTED_CODEX)
        program.chmod(0o755)
        providers = tmp_path / "providers.json"
        providers.write_text(json.dumps({"providers": {"codex": {
            "api_mode": "codex_exec", "env": "OEH_CODEX_HOME", "program": str(program),
            "reasoning_effort": "high"}}}))
        monkeypatch.setenv("OEH_CODEX_HOME", str(home))
        return providers, home
    return make


@pytest.fixture
def robosuite_python(tmp_path):
    """Stand-in LIBERO interpreter that reports a robosuite 1.4.0 holding the fixture config."""
    package = tmp_path / "libero-site/robosuite"
    shutil.copytree(ROBOSUITE_FIXTURE, package)
    python = tmp_path / "libero-python"
    python.write_text("#!/bin/sh\necho '" + json.dumps({"package": str(package), "version": "1.4.0"}) + "'\n")
    python.chmod(0o755)
    return python
