"""Runner service-boundary tests; no GPU, kernel process, or network is used."""
import asyncio
import copy
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from oeh_vla.trajectory import CAMERAS, EpisodeWriter, load_array, validate_episode

SPEC = importlib.util.spec_from_file_location(
    "vla_trial", Path(__file__).resolve().parents[1] / "experiments/harness-vla/run_episode.py"
)
trial = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trial)
SHA = "a" * 64


def observation(step=0):
    return {**{key: np.arange(36, dtype=np.uint8).reshape(3, 4, 3) for key in CAMERAS},
            "states": np.zeros(14, np.float32), "instruction": "Lift the cup.",
            "eef_positions": np.zeros((2, 3), np.float32),
            "eef_quaternions_wxyz": np.tile([1., 0., 0., 0.], (2, 1)),
            "capture_timestamp_ns": 1000 + step, "sim_time_s": step * .04,
            "episode_id": "episode", "step_id": step,
            "remaining_steps": 700 - step, "oracle_success": True}


def metadata():
    return {"inferences": 0, "action_dim": 14, "action_horizon": 50,
            "backend": "OpenPI/JAX", "checkpoint_sha256": SHA}


def policy_fixture(reply):
    ws = SimpleNamespace(sent=[], recv=lambda **_: reply)
    ws.send = lambda value: ws.sent.append(copy.deepcopy(value))
    policy = trial.Policy.__new__(trial.Policy)
    policy.ws = ws
    policy.metadata = metadata()
    policy.index = 0
    policy.codec = SimpleNamespace(packb=lambda x: x, unpackb=lambda x: x)
    return policy


def policy_reply(**updates):
    value = {"actions": np.full((50, 14), .1234567890123, np.float64),
             "policy_identity": {"checkpoint_sha256": SHA, "inference_index": 0}}
    value.update(updates)
    return value


def test_policy_only_sends_rgb_proprioception_instruction_and_preserves_raw():
    reply = policy_reply()
    reply["actions"][:, 6] = 1.004123456789
    policy = policy_fixture(reply)
    obs = observation()
    raw, elapsed = policy.infer(obs)
    sent = policy.ws.sent[0]
    assert set(sent) == {"state", "images", "prompt"}
    assert set(sent["images"]) == set(CAMERAS)
    for camera in CAMERAS:
        np.testing.assert_array_equal(sent["images"][camera], obs[camera].transpose(2, 0, 1))
    assert sent["prompt"] == obs["instruction"]
    assert raw.dtype == np.float64
    assert raw[0, 6] > 1  # Raw evidence is not silently clipped.
    np.testing.assert_array_equal(raw, reply["actions"])
    assert policy.index == 1 and elapsed >= 0


@pytest.mark.parametrize("identity", [
    {}, {"checkpoint_sha256": "b" * 64, "inference_index": 0},
    {"checkpoint_sha256": SHA, "inference_index": 1},
])
def test_policy_rejects_wrong_checkpoint_and_sequence(identity):
    policy = policy_fixture(policy_reply(policy_identity=identity))
    with pytest.raises(RuntimeError, match="identity/sequence"):
        policy.infer(observation())
    assert policy.index == 0


@pytest.mark.parametrize("actions", [np.zeros((49, 14)), np.zeros((50, 13)), np.full((50, 14), np.nan)])
def test_policy_rejects_invalid_action_arrays(actions):
    policy = policy_fixture(policy_reply(actions=actions))
    with pytest.raises(RuntimeError, match="invalid policy action"):
        policy.infer(observation())
    assert policy.index == 0


def test_policy_server_error_is_not_an_action_chunk():
    policy = policy_fixture("upstream inference failed")
    with pytest.raises(RuntimeError, match="upstream inference failed"):
        policy.infer(observation())
    assert policy.index == 0


class ScriptedRPC:
    def __init__(self, chunk=None, obs=None, stop=None):
        self.calls = []
        self.chunk = chunk if chunk is not None else self.result()
        self.obs = observation(1) if obs is None else obs
        self.stop_reply = stop if stop is not None else {
            "stopped": True, "queue_cleared": True, "generation": 7, "detail": "latched"}

    @staticmethod
    def result():
        return {"episode_id": "episode", "step_id": 1, "steps": [{
            "episode_id": "episode", "step_id": 1, "valid": True,
            "executed_action": np.full(14, .25, np.float32),
            "terminated": False, "truncated": False, "success": False}]}

    def request(self, op, **kwargs):
        self.calls.append((op, copy.deepcopy(kwargs)))
        if op == "chunk_step":
            return copy.deepcopy(self.chunk)
        if op == "teacher_observation":
            return copy.deepcopy(self.obs)
        if op == "oeh_stop":
            if isinstance(self.stop_reply, Exception):
                raise self.stop_reply
            return copy.deepcopy(self.stop_reply)
        if op == "oeh_resume":
            return {"generation": kwargs["generation"]}
        raise AssertionError(op)


def backend(client):
    return trial.SimulatorBackend(client, {"episode_id": "episode", "step_id": 0})


def test_native_receipt_drives_executed_evidence_and_observation_identity():
    rpc = ScriptedRPC()
    simulator = backend(rpc)
    action = np.full(14, .25, np.float64)
    receipt = asyncio.run(simulator.step(action))
    assert simulator.step_id == 1
    assert receipt is simulator.last_receipt
    # Successful execution requires the independently returned native receipt.
    np.testing.assert_array_equal(receipt["executed_action"], np.full(14, .25, np.float32))
    assert receipt["terminal"] is False
    assert [call[0] for call in rpc.calls] == ["chunk_step", "teacher_observation"]
    first, second = [call[1] for call in rpc.calls]
    assert first["step_id"] == 0 and second["step_id"] == 1
    assert first["actions"].dtype == np.float32 and first["actions"].shape == (1, 14)


def test_native_command_mismatch_is_not_successfully_executed():
    simulator = backend(ScriptedRPC())
    with pytest.raises(RuntimeError, match="executed command differs"):
        asyncio.run(simulator.step(np.full(14, .125)))
    assert simulator.last_receipt is None


@pytest.mark.parametrize("change", [
    {"episode_id": "other"}, {"step_id": 2},
    {"steps": []}, {"steps": [{"valid": False}]},
])
def test_invalid_native_envelope_or_receipt_cannot_be_success(change):
    value = ScriptedRPC.result()
    value.update(change)
    simulator = backend(ScriptedRPC(chunk=value))
    with pytest.raises(RuntimeError):
        asyncio.run(simulator.step(np.zeros(14)))
    assert simulator.last_receipt is None


@pytest.mark.parametrize("where,field,value", [
    ("row", "step_id", 99), ("row", "episode_id", "wrong"),
    ("observation", "step_id", 0), ("observation", "episode_id", "wrong"),
])
def test_stale_native_row_or_observation_is_rejected(where, field, value):
    chunk, obs = ScriptedRPC.result(), observation(1)
    (chunk["steps"][0] if where == "row" else obs)[field] = value
    simulator = backend(ScriptedRPC(chunk=chunk, obs=obs))
    with pytest.raises(RuntimeError):
        asyncio.run(simulator.step(np.zeros(14)))
    assert simulator.last_receipt is None


def test_stop_ack_and_generation_are_required_for_resume():
    simulator = backend(ScriptedRPC())
    with pytest.raises(RuntimeError, match="stop receipt"):
        asyncio.run(simulator.resume())
    ack = asyncio.run(simulator.stop())
    assert ack.acknowledged
    asyncio.run(simulator.resume())
    assert simulator.client.calls[-1] == ("oeh_resume", {
        "episode_id": "episode", "step_id": 0, "generation": 7})


@pytest.mark.parametrize("stopped,cleared", [(False, True), (True, False), (False, False)])
def test_negative_stop_ack_is_not_a_success(stopped, cleared):
    rpc = ScriptedRPC(stop={"stopped": stopped, "queue_cleared": cleared, "generation": 1, "detail": "failure"})
    ack = asyncio.run(backend(rpc).stop())
    assert not ack.acknowledged


def test_stop_transport_failure_propagates():
    with pytest.raises(TimeoutError, match="native stop"):
        asyncio.run(backend(ScriptedRPC(stop=TimeoutError("native stop"))).stop())


class TrialFixture:
    """Mock services around the real runner, executor, plugin body, and archive."""
    def __init__(self, monkeypatch, tmp_path, *, slow_step=False, stop_failure_after=None):
        self.tmp = tmp_path
        self.slow_step = slow_step
        self.trace = []
        self.commands = []
        self.tasks = []
        self.step_started = threading.Event()
        self.step_id = 0
        self.generation = 0
        self.raw = np.full((50, 14), .1234567890123, np.float64)
        self.raw[:, 6] = 1.004123456789
        self.raw[:, 13] = -.004123456789
        fixture = self
        limits = [[-2., 2.] for _ in range(14)]
        for index in (6, 13):
            limits[index] = [0., 1.]
        self.reset = {"episode_id": "episode", "step_id": 0, "instruction": "Lift the cup.",
                      "metadata": {"oeh_joint_bounds": limits, "task": "test_task", "control_dt": .04,
                                   "oeh_calibration": {"fixture": "test only"}}}

        class RPC:
            def __init__(self, *args, **kwargs):
                pass

            def request(self, op, **kwargs):
                if op == "metadata":
                    return {"fixture": True}
                if op == "reset":
                    return copy.deepcopy(fixture.reset)
                if op == "oeh_stop":
                    fixture.generation += 1
                    fixture.trace.append("stop_ack")
                    accepted = stop_failure_after is None or fixture.generation < stop_failure_after
                    return {"stopped": accepted, "queue_cleared": accepted,
                            "generation": fixture.generation, "detail": "mock synchronous latch"}
                if op == "oeh_resume":
                    return {"generation": kwargs["generation"]}
                if op == "teacher_observation":
                    return observation(fixture.step_id)
                if op == "chunk_step":
                    fixture.step_started.set()
                    if fixture.slow_step:
                        time.sleep(.06)
                    fixture.step_id += 1
                    fixture.commands.append(kwargs["actions"].copy())
                    fixture.trace.append("step_completed")
                    row = {"episode_id": "episode", "step_id": fixture.step_id, "valid": True,
                           "executed_action": kwargs["actions"][0].copy(),
                           "terminated": not fixture.slow_step, "truncated": False, "success": False}
                    return {"episode_id": "episode", "step_id": fixture.step_id, "steps": [row]}
                if op == "finish_pilot":
                    return {"terminated": not fixture.slow_step, "truncated": False,
                            "success": False, "reason": kwargs["reason"]}
                raise AssertionError(op)

            def close(self):
                fixture.trace.append("sim_close")

        class FakePolicy:
            def __init__(self, port):
                self.metadata = metadata()
                self.index = 0
                self.ws = SimpleNamespace(close=lambda: None)

            def infer(self, obs):
                self.index += 1
                return fixture.raw.copy(), .001

        class FakeBrain:
            async def attach(self, client):
                fixture.brain = self

        class Turn:
            last_proposal_id = "kernel-fixture-proposal"

            async def propose(self, name, params, timeout):
                context = SimpleNamespace(cancelled=asyncio.Event(), heartbeat=lambda: None)
                result = await fixture.plugin.execute_chunk(params, context)
                return {"outcome": "executed", "result": result}

            async def done(self):
                fixture.trace.append("turn_done")

        class FakeClient:
            @classmethod
            async def connect_uds(cls, *args, **kwargs):
                return cls()

            async def call(self, method, params=None):
                if method == "robot/state":
                    return {"fsm": "STANDING", "state": {"gravity_proj_z": 1}}
                if method == "event/emit":
                    fixture.tasks.append(asyncio.create_task(fixture.brain.on_turn(Turn())))
                    if fixture.slow_step:
                        assert await asyncio.to_thread(fixture.step_started.wait, 1)
                    return {}
                raise AssertionError(method)

            async def close(self):
                pass

        class FakePlugin(trial.VLAPlugin):
            async def register(self, client):
                fixture.plugin = self

            async def unregister(self):
                self.last_stop_ack = await self.executor.cancel()
                # Match SDK disposal: await active execution callbacks to settle.
                await asyncio.gather(*fixture.tasks, return_exceptions=True)
                fixture.trace.append("unregistered")

        class TracedWriter(EpisodeWriter):
            def finalize(self, *args, **kwargs):
                fixture.trace.append("finalize")
                return super().finalize(*args, **kwargs)

        class Process:
            def __init__(self, args, **kwargs):
                self.returncode = None
                patch_path = Path(args[args.index("--patch") + 1])
                socket = Path(json.loads(patch_path.read_text())[0]["config"]["uds"])
                socket.touch()

            def poll(self):
                return self.returncode

            def send_signal(self, _):
                self.returncode = 0

            def kill(self):
                self.returncode = -9

            def wait(self, timeout=None):
                return self.returncode

        for name in ("hybrid_rollout", "hybrid_rollout.robodojo", "hybrid_rollout.robodojo.robodojo_server"):
            package = ModuleType(name)
            package.__path__ = []
            monkeypatch.setitem(sys.modules, name, package)
        protocol = ModuleType("hybrid_rollout.robodojo.robodojo_server.protocol")
        protocol.RPCClient = RPC
        monkeypatch.setitem(sys.modules, protocol.__name__, protocol)
        for name, value in {"Client": FakeClient, "Brain": FakeBrain, "Policy": FakePolicy,
                            "VLAPlugin": FakePlugin, "EpisodeWriter": TracedWriter}.items():
            monkeypatch.setattr(trial, name, value)
        monkeypatch.setattr(trial.subprocess, "Popen", Process)
        monkeypatch.setattr(trial.subprocess, "check_output", lambda *args, **kwargs: "fixture-commit\n")
        self.args = SimpleNamespace(client_root=tmp_path, output=tmp_path / "run", kernel=tmp_path / "kernel",
                                    policy_port=1, sim_port=2, layout_id=0, max_chunks=1,
                                    chunk_timeout=3., episode_timeout=.005 if slow_step else 3.)

    def records(self):
        return [json.loads(line) for line in (self.args.output / "trajectory/records.jsonl").read_text().splitlines()]


def test_runner_preserves_float64_proposal_and_clipped_float32_execution(monkeypatch, tmp_path):
    fixture = TrialFixture(monkeypatch, tmp_path)
    asyncio.run(trial.run(fixture.args))
    path = fixture.args.output / "trajectory"
    records = fixture.records()
    proposal = next(record for record in records if record["type"] == "proposal")
    transition = next(record for record in records if record["type"] == "transition")
    raw = load_array(path, proposal["actions"])
    executed = load_array(path, transition["executed_action"])
    assert raw.dtype == np.float64 and executed.dtype == np.float32
    np.testing.assert_array_equal(raw, fixture.raw)
    np.testing.assert_array_equal(load_array(path, transition["proposed_action"]), fixture.raw[0])
    expected = fixture.raw[0].astype(np.float32)
    expected[[6, 13]] = [1., 0.]
    np.testing.assert_array_equal(executed, expected)
    np.testing.assert_array_equal(fixture.commands[0][0], expected)
    assert transition["metadata"]["action_transform"]
    summary = validate_episode(path)
    assert summary["counts"]["transitions"] == 1
    assert not summary["training_eligible"]
    assert json.loads((fixture.args.output / "result.json").read_text())["gpt_calls"] == 0


def test_timeout_stops_and_records_late_native_step_before_finalizing(monkeypatch, tmp_path):
    fixture = TrialFixture(monkeypatch, tmp_path, slow_step=True)
    with pytest.raises(TimeoutError):
        asyncio.run(trial.run(fixture.args))
    assert fixture.step_id == 1  # The in-flight native command really completed in the mock.
    assert fixture.trace.index("step_completed") < fixture.trace.index("finalize")
    summary = validate_episode(fixture.args.output / "trajectory")
    assert summary["status"] == "aborted"
    assert summary["counts"]["transitions"] == 1
    assert summary["native_outcome"]["success"] is None
    assert any(record["type"] == "event" and record["event_type"] == "stop_before_finalize"
               and record["payload"]["stop_ack"]["stopped"] for record in fixture.records())


def test_negative_final_stop_ack_is_preserved_and_prevents_completed_archive(monkeypatch, tmp_path):
    # Reset and native-terminal stop work; the final pre-seal stop does not.
    fixture = TrialFixture(monkeypatch, tmp_path, stop_failure_after=3)
    with pytest.raises(RuntimeError, match="stop was not acknowledged"):
        asyncio.run(trial.run(fixture.args))
    summary = validate_episode(fixture.args.output / "trajectory")
    assert summary["status"] == "aborted"
    assert summary["native_outcome"]["success"] is None
    assert summary["counts"]["transitions"] == 1
    assert not (fixture.args.output / "result.json").exists()
    failures = [record for record in fixture.records()
                if record["type"] == "event" and record["event_type"] == "stop_before_finalize"
                and not record["payload"]["stop_ack"]["stopped"]]
    assert failures
    shutdown = json.loads((fixture.args.output / "shutdown-stop-ack.json").read_text())
    assert shutdown["stop_ack"]["stopped"] is False


def test_native_runner_archives_intent_and_reports_usage_without_external_brain(monkeypatch, tmp_path):
    from oeh_vla import native_action
    fixture = TrialFixture(monkeypatch, tmp_path)
    fixture.args.native_brain = True
    fixture.args.brain_script = tmp_path / "synthetic-model.yaml"
    fixture.args.kernel.write_bytes(b"synthetic kernel identity")
    monkeypatch.setattr(trial.subprocess, "check_output",
                        lambda *args, **kwargs: "fixture-commit\n" if kwargs.get("text") else b"fixture diff\n")
    spec = importlib.util.spec_from_file_location("native_driver", SPEC.origin.replace("run_episode.py", "native_driver.py"))
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setitem(sys.modules, "native_driver", driver)

    class NativePlugin(native_action.NativeActionPlugin):
        async def register(self, client):
            fixture.plugin = self
        async def unregister(self):
            await self.quiesce()

    class Supervisor:
        def __init__(self, client, output):
            pass
        async def start(self):
            pass
        async def decide(self, payload, timeout):
            context = SimpleNamespace(cancelled=asyncio.Event(), heartbeat=lambda: None,
                                      trace_id="synthetic-native-trace", exec_id="synthetic-exec")
            await fixture.plugin.act({"observation_id": payload["observation_id"],
                                      "subgoal": "Synthetic selected subgoal", "execute_steps": 4}, context)
            return {"turn_end": {"trace_id": context.trace_id}}
        def usage(self):
            return {"input_tokens": 77, "output_tokens": 11, "source": "synthetic fixture"}

    monkeypatch.setattr(native_action, "NativeActionPlugin", NativePlugin)
    monkeypatch.setattr(driver, "NativeSupervisor", Supervisor)
    asyncio.run(trial.run(fixture.args))
    assert not hasattr(fixture, "brain")  # External Python Brain was never attached.
    result = json.loads((fixture.args.output / "result.json").read_text())
    assert "gpt_tokens" not in result and "gpt_calls" not in result
    assert result["native_brain_usage"]["input_tokens"] == 77
    records = fixture.records()
    intent = next(row for row in records if row.get("event_type") == "native_brain_intent")
    proposal = next(row for row in records if row["type"] == "proposal")
    assert intent["payload"]["params"]["subgoal"] == "Synthetic selected subgoal"
    assert proposal["proposal"]["native_intent"] == intent["payload"]["params"]
    assert proposal["proposal"]["execute_prefix"] == 4
    path = fixture.args.output / "trajectory"
    np.testing.assert_array_equal(load_array(path, proposal["actions"]), fixture.raw)
    summary = validate_episode(path)
    assert summary["counts"]["transitions"] == 1 and not summary["training_eligible"]
    identity = json.loads((fixture.args.output / "run-identity.json").read_text())
    assert identity["data_kind"] == "synthetic" and identity["native_brain"]["scripted"]
