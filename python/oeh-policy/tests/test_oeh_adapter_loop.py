"""The adapters the RoboDojo campaign launches, through the pinned official loop and the real kernel.

Conditions 2 and 3 launch `OEHEval<Source>` (oeh_eval.install), whose native loop must hold OEH execution
leases: every native step authorized before submission and acknowledged after it, the runtime's evidence
drained into the sidecar. The direct condition's adapter records the same native observation with the same
fingerprint, whatever types RoboDojo hands over (float32 poses, one-element lists for the grippers).
"""
import copy
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from oeh_policy.cli import freeze, install as install_internal

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")

FIXTURES = Path(__file__).resolve().parents[2] / "oeh-eval/tests/fixtures"


@pytest.fixture
def xpolicylab(tmp_path, monkeypatch):
    """A pinned-shape XPolicyLab tree with the three generated adapters, importable as `XPolicyLab`."""
    from oeh_eval.install import install_direct_adapter, install_oeh_adapter
    xpl = tmp_path / "XPolicyLab"
    official = xpl / "policy/OpenWAM"
    (official / "OpenWAM").mkdir(parents=True)
    for package in (xpl, xpl / "policy", official):
        (package / "__init__.py").write_text("")
    shutil.copy2(FIXTURES / "xpolicylab_openwam_deploy.py", official / "deploy.py")
    for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh"):
        (official / name).write_text("# official fixture\n")
    (official / "model.py").write_text("# the official OpenWAM adapter; the test supplies Model\n")
    (official / "deploy.yml").write_text("policy_name: OpenWAM\neval_batch: true\n")
    adapters = {"direct": install_direct_adapter(xpl), "internal": install_internal(xpl)}
    adapters["oeh"] = install_oeh_adapter(xpl, adapters["internal"].name)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield adapters
    for name in [name for name in sys.modules if name == "XPolicyLab" or name.startswith("XPolicyLab.")]:
        del sys.modules[name]


def native_observation():
    """What RoboDojo's task env returns: float32 pose arrays, one-element lists for the gripper openings."""
    rng = np.random.default_rng(3)
    state = {"left_ee_pose": np.array([.21, .11, .52, 1, 0, 0, 0], np.float32) + np.float32(1e-3) * rng.random(7, np.float32),
             "right_ee_pose": np.array([.2, -.1, .5, 1, 0, 0, 0], np.float32),
             "left_ee_joint_state": [0.25], "right_ee_joint_state": [0.9]}
    for arm in ("left", "right"):
        pose = state[arm + "_ee_pose"]
        pose[3:] /= np.linalg.norm(pose[3:])
    return {"vision": {camera: {"color": rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)}
                       for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
            "state": state, "instruction": "Put the objects away and return the arms."}


class Env:
    def __init__(self, steps):
        self.obs, self.steps, self.limit, self.actions = native_observation(), 0, steps, []

    def is_episode_end(self):
        return self.steps >= self.limit

    def get_obs(self):
        return copy.deepcopy(self.obs)

    def take_action(self, action):
        self.steps += 1
        self.actions.append(copy.deepcopy(action))
        self.obs["state"].update(copy.deepcopy(action))


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_oeh_adapter_holds_leases_and_fingerprints_like_the_direct_adapter(xpolicylab, config, backend, tmp_path,
                                                                              monkeypatch):
    from oeh_eval.campaign import _import_sidecar
    from oeh_eval.install import OEH_DEPLOY_SOURCE, oeh_adapter_issues
    from oeh_policy.contracts import digest
    from oeh_policy.model import Model

    assert (xpolicylab["oeh"] / "deploy.py").read_text() == OEH_DEPLOY_SOURCE
    assert oeh_adapter_issues(xpolicylab["oeh"]) == []
    official = importlib.import_module("XPolicyLab.policy.OpenWAM.model")
    official.Model = lambda cfg: backend
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "normalization_stats.npy").write_bytes(b"synthetic normalization fixture")
    source = tmp_path / "OpenWAM-source"
    (source / "openwam").mkdir(parents=True)
    (source / "openwam/__init__.py").write_text("# synthetic OpenWAM source\n")
    config.update(identity_paths=[official.__file__], native_step_limit=5,
                  openwam={"ckpt_dir": str(checkpoint), "openwam_root": str(source), "action_type": "ee"})
    template = tmp_path / "template.json"
    template.write_text(json.dumps(config))
    frozen = tmp_path / "fast.frozen.json"
    freeze(template, frozen)
    permitted = "vision,state,instruction,task_instruction,env_idx"
    monkeypatch.setenv("OEH_EVAL_PERMITTED_OBSERVATIONS", permitted)
    monkeypatch.setenv("OEH_EVAL_INTERNAL_CONFIG", json.dumps({"policy_config": str(frozen)}))
    monkeypatch.setenv("ROBODOJO_RUN_ID", "oeh-adapter-loop")

    # Condition 2: the launched OEHEval adapter against the real OEH Model (one policy-server process).
    oeh_sidecar = tmp_path / "oeh/policy-events.jsonl"
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(oeh_sidecar))
    model = Model({"action_type": "ee"})

    class Server:
        """XPolicyLab's call dispatch: method(obs) or method()."""
        def call(self, func_name, obs=None):
            method = getattr(model, func_name)
            return method() if obs is None else method(obs)

    env = Env(steps=5)
    deploy = importlib.import_module(f"XPolicyLab.policy.{xpolicylab['oeh'].name}.deploy")
    # RoboDojo's env.reset() resets the policy itself (src/eval_client/eval_env.py:245 at ee67a14) before the
    # official episode resets it again (policy/OpenWAM/deploy.py:2): two resets reach the server per episode.
    Server().call(func_name="reset")
    deploy.eval_one_episode(TASK_ENV=env, model_client=Server())  # as XPolicyLab's env client calls it
    rows = events(oeh_sidecar)
    kinds = [row["kind"] for row in rows]
    assert backend.resets == 2 and kinds.count("policy_reset_repeated") == 1  # both reach OpenWAM, as in direct
    assert not (oeh_sidecar.parent / "policy-fatal.json").exists()
    # The official loop runs whole chunks and checks the end between them: the third two-row chunk runs to its end.
    assert env.steps == 6 and kinds.count("native_action_submitted") == 6
    assert kinds.count("oeh_receipt") == 6 and kinds.count("action_executed") == 6
    assert backend.calls == 3  # chunks of two rows; every native step was authorized, then acknowledged

    class Recorder:
        manifest = {"scenario": {"permitted_observations": permitted.split(",")},
                    "condition": {"model": {}}}
        path = oeh_sidecar.parent

        def __init__(self):
            self.kinds = []

        def append(self, kind, payload):
            self.kinds.append(kind)

        def attach(self, name, path):
            pass

    summary = _import_sidecar(Recorder(), oeh_sidecar)  # the campaign accepts the OEH evidence as recorded
    # Three two-row chunks were admitted and executed; the official loop's end check followed the sixth step.
    assert (summary["oeh_admissions"], summary["oeh_receipts"], summary["executed_actions"]) == (6, 6, 6)

    # Condition 1: the direct adapter records the same native observation (a model client fixture).
    direct_sidecar = tmp_path / "direct/policy-events.jsonl"
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(direct_sidecar))

    direct_backend = type(backend)()  # the direct condition's own OpenWAM Model stand-in

    class DirectServer:
        """The same XPolicyLab dispatch, straight to the OpenWAM Model (condition 1)."""
        def call(self, func_name, obs=None):
            method = getattr(direct_backend, func_name)
            return method() if obs is None else method(obs)

    direct = importlib.import_module(f"XPolicyLab.policy.{xpolicylab['direct'].name}.deploy")
    DirectServer().call(func_name="reset")  # RoboDojo's env.reset(), as above
    direct_env = Env(steps=5)
    direct.eval_one_episode(TASK_ENV=direct_env, model_client=DirectServer())
    assert direct_backend.resets == backend.resets == 2  # OpenWAM sees the same resets in both conditions
    # The same native actions, step for step, to the last chunk's end.
    assert [digest(action) for action in direct_env.actions] == [digest(action) for action in env.actions]
    first = {name: next(row["payload"] for row in events(path) if row["kind"] == "observation")
             for name, path in (("oeh", oeh_sidecar), ("direct", direct_sidecar))}
    assert first["oeh"]["sha256"] == first["direct"]["sha256"]
    assert first["oeh"]["descriptor"]["state"] == first["direct"]["descriptor"]["state"]
