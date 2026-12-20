"""Official episode fixture -> one-payload Model calls -> real kernel -> fake native env."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest

from oeh_policy.cli import freeze
from oeh_policy.deploy import eval_one_episode
from oeh_policy.evidence import validate_attempt
from oeh_policy.model import Model


pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="requires built real kernel")


def _model(config, backend, tmp_path, monkeypatch):
    """The OEH Model endpoint over a synthetic OpenWAM adapter and a frozen fast configuration."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "normalization_stats.npy").write_bytes(b"synthetic normalization fixture")
    source = tmp_path / "source"
    (source / "openwam").mkdir(parents=True)
    (source / "openwam/__init__.py").write_text("# synthetic model implementation\n")
    adapter = tmp_path / "model.py"
    adapter.write_text("# synthetic upstream adapter fixture\n")
    for name in ("XPolicyLab", "XPolicyLab.policy", "XPolicyLab.policy.OpenWAM"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    module = ModuleType("XPolicyLab.policy.OpenWAM.model")
    module.__file__ = str(adapter)
    module.Model = lambda cfg: backend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    fixture = Path(__file__).resolve().parents[3] / "python/oeh-eval/tests/fixtures/xpolicylab_openwam_deploy.py"
    spec = importlib.util.spec_from_file_location("XPolicyLab.policy.OpenWAM.deploy", fixture)
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    monkeypatch.setitem(sys.modules, spec.name, deploy)
    config.update(identity_paths=[str(adapter)], openwam={"ckpt_dir": str(checkpoint),
                  "openwam_root": str(source), "action_type": "ee"})
    template = tmp_path / "template.json"
    template.write_text(json.dumps(config))
    frozen = tmp_path / "frozen.json"
    freeze(template, frozen)
    monkeypatch.setenv("OEH_EVAL_INTERNAL_CONFIG", json.dumps({"policy_config": str(frozen)}))
    monkeypatch.setenv("ROBODOJO_RUN_ID", "synthetic-endpoint")
    sidecar = tmp_path / "native/events.jsonl"
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
    return Model({"action_type": "ee"}), frozen, sidecar


def test_a_reset_before_the_first_observation_repeats_and_a_later_one_is_refused(config, observation, backend,
                                                                                    tmp_path, monkeypatch):
    model, _, sidecar = _model(config, backend, tmp_path, monkeypatch)
    fatal = sidecar.parent / "policy-fatal.json"
    try:
        identity = model.reset()          # RoboDojo's env.reset() (src/eval_client/eval_env.py:245 at ee67a14)
        assert model.reset() == identity  # the official episode's own reset (policy/OpenWAM/deploy.py:2): same episode
        assert backend.resets == 2        # the OpenWAM Model sees both resets, as in the direct condition
        assert not fatal.exists()
        model.update_obs(copy.deepcopy(observation))
        with pytest.raises(RuntimeError, match="one episode"):
            model.reset()                 # after the first observation a new episode needs a fresh server
        assert backend.resets == 2
        events = model.drain_events()
        assert [e["payload"]["count"] for e in events if e["kind"] == "policy_reset_repeated"] == [1]
        assert sum(e["kind"] == "policy_identity" for e in events) == 1
    finally:
        model.close_episode()
    # The refusal tells the evaluator this server has no further episode (RoboDojo's client would cycle seeds).
    assert json.loads(fatal.read_text())["reason"] == "reset after this policy server's one episode"
    with pytest.raises(RuntimeError, match="one episode"):
        model.reset()
    assert json.loads(fatal.read_text())["reason"] == "reset after this policy server's one episode"  # first kept


def test_a_failed_runtime_start_is_fatal_and_later_resets_are_refused(config, backend, tmp_path, monkeypatch):
    from oeh_policy.runtime import Runtime

    async def failing_start(self):
        raise RuntimeError("brain preflight failed: codex unavailable")  # e.g. a Codex outage at a hybrid start

    model, _, sidecar = _model(config, backend, tmp_path, monkeypatch)
    monkeypatch.setattr(Runtime, "start", failing_start)
    with pytest.raises(RuntimeError, match="brain preflight failed"):
        model.reset()
    assert model.loop.is_closed()
    fatal = json.loads((sidecar.parent / "policy-fatal.json").read_text())
    assert fatal["reason"] == "policy runtime failed to start: RuntimeError: brain preflight failed: codex unavailable"
    with pytest.raises(RuntimeError, match="one episode"):
        model.reset()                     # RoboDojo's next seed: refused, the first reason kept
    assert backend.resets == 0


@pytest.mark.slow  # holds the GIL for 5 s, past the kernel's 3 x 1 s plugin heartbeat
def test_the_motion_plugin_survives_a_native_call_that_holds_the_gil(config, observation, backend, tmp_path,
                                                                     monkeypatch):
    """RoboTwin's simulator shares the runtime's process: on the pod its first render held the GIL for 7 s, the loop
    thread sent no plugin heartbeat, the kernel disposed the motion plugin and refused every decision."""
    import ctypes

    model, _, _ = _model(config, backend, tmp_path, monkeypatch)
    try:
        model.reset()
        ctypes.PyDLL(None).sleep(5)  # a native call that keeps the GIL (PyDLL does not release it), past 3 x 1 s
        model.update_obs(copy.deepcopy(observation))
        actions = model.get_action()
        assert len(actions) == 2  # the decision was admitted: the capability is still registered
        stopped = [e for e in model.drain_events() if e["kind"] in ("execution_stopped", "attempt_closed")]
        assert stopped == []
    finally:
        model.close_episode()


def test_endpoint_official_loop_and_sealed_native_receipts(config, observation, backend, tmp_path, monkeypatch):
    model, frozen, sidecar = _model(config, backend, tmp_path, monkeypatch)
    # The report is the frozen OpenWAM block OEH hands the official Model, not the launcher's model_cfg.
    reported = json.loads((sidecar.parent / "runtime-config-policy.json").read_text())
    assert reported["constructor_args"] == json.loads(frozen.read_text())["openwam"]

    class Client:
        # This is the pinned generic XPolicyLab CALL dispatch: method(obs) or
        # method(). Unknown kwargs cannot accidentally pass this test.
        def call(self, func_name, obs=None):
            method = getattr(model, func_name)
            return method() if obs is None else method(obs)

    class Env:
        def __init__(self):
            self.steps = 0
            self.obs = copy.deepcopy(observation)
        def get_obs(self):
            return copy.deepcopy(self.obs)
        def is_episode_end(self):
            return self.steps >= 1  # latched, as RoboDojo's end flag is
        def take_action(self, action):
            self.steps += 1
            self.obs["state"].update(action)

    env = Env()
    try:
        eval_one_episode(env, Client())
    finally:
        model.close_episode()
    assert env.steps == 2  # the official loop finishes the two-action chunk, then its end check ends the episode
    assert json.loads((sidecar.parent / "runtime-config-env.json").read_text())["entry"] == "eval_client"
    assert model.loop.is_closed() and not model.thread.is_alive()
    assert model.drain_events() == []  # runner already drained the sealed events
    directory = Path(config["output"]) / "synthetic-endpoint/fast"
    report = validate_attempt(directory, sidecar)
    assert report["integrity_ok"], report
    assert report["native_boundary_checked"] and report["executed_steps"] == 2
    rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
    assert sum(row["kind"] == "oeh_receipt" for row in rows) == 2
    # A valid hash/receipt inside the runtime is insufficient if the native
    # submission boundary is missing. Joining both streams is mandatory.
    sidecar.write_text("\n".join(json.dumps(row) for row in rows if row["kind"] != "native_action_submitted"))
    assert not validate_attempt(directory, sidecar)["integrity_ok"]
    with pytest.raises(RuntimeError, match="one episode"):
        model.reset()


def test_a_codex_teacher_starts_with_the_policy_server_and_its_first_reset_takes_it(config, backend, tmp_path,
                                                                                    monkeypatch):
    from oeh_policy import codex_teacher
    from test_codex_teacher import FAKE, codex_program
    state = tmp_path / "fake-state"
    state.mkdir()
    monkeypatch.setenv("FAKE_CODEX_STATE", str(state))
    monkeypatch.setenv("FAKE_CODEX_PLAN", json.dumps([{"mode": "student", "steps": 3}]))
    assert FAKE.is_file()
    started = []
    real = codex_teacher.prestart
    monkeypatch.setattr(codex_teacher, "prestart", lambda cfg, prompt: started.append(cfg["model"]) or real(cfg, prompt))
    config.update(mode="review", max_chunk_steps=4, decision_seconds=5, review={
        "call_seconds": 3, "hold_reserve_s": 1, "teacher_max_wait_s": 30, "turn_seconds": 200,
        "task": "classify_objects",
        "teacher": {"api": "codex_app_server", "model": "gpt-6-luna", "reasoning_effort": "xhigh",
                    "request_timeout_s": 10, "max_attempts": 1, "retry_delays_s": [0], **codex_program(tmp_path)}})
    model, _, _ = _model(config, backend, tmp_path, monkeypatch)
    try:
        assert started == ["gpt-6-luna"] and model.teacher_start is not None  # before any client call
        assert model.teacher_start.done()  # finished before the server is ready, outside the first reset's bound
        model.reset()
        assert model.teacher_start is None
        events = model.drain_events()
        preflight = next(e["payload"] for e in events if e["kind"] == "teacher_preflight")
        assert preflight["prestarted"] is True
    finally:
        model.close_episode({"reason": "test_end"})
    assert model.runtime.teacher_model_client.server is None
