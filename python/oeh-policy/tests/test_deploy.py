import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import pytest

from oeh_eval.record import (observation_bytes, observation_file_sha, observation_files, sha_bytes,
                             stored_locations)
from oeh_policy.contracts import digest, encoded
from oeh_policy.deploy import NativeGateway, eval_one_episode


class Log:
    def __init__(self):
        self.events = []
    def append(self, kind, payload):
        self.events.append((kind, payload))
    def observation(self, obs):
        self.events.append(("observation", obs))
        return obs
    # oeh_eval.direct_bridge.ModelClientProxy tells the log when held observations are replaced or read (evidence
    # retention); this fake keeps no frames.
    def observations_replaced(self):
        pass
    def observations_read(self):
        pass


class Env:
    def __init__(self, observation, *, fail=False):
        self.obs = observation
        self.steps = 0
        self.fail = fail
        self.ends = self.reads = 0
    def is_episode_end(self):
        self.ends += 1
        return self.steps >= 1
    def get_obs(self):
        self.reads += 1
        return copy.deepcopy(self.obs)
    def take_action(self, action):
        self.steps += 1
        if self.fail:
            raise RuntimeError("ambiguous native failure")
        self.obs["state"].update(action)


class Client:
    def __init__(self, action, chunk=3):
        self.action, self.chunk = action, chunk
        self.calls = []
    def call(self, func_name, obs=None):
        # XPolicyLab's actual TCP/WS contract forwards only one `obs` payload.
        self.calls.append((func_name, {"obs": obs}))
        if func_name == "get_action":
            return [self.action] * self.chunk
        if func_name == "before_action":
            return {"action_sha256": digest(obs), "trace_id": "fixture"}
        if func_name == "drain_events":
            return []


def test_native_failure_is_not_retried_or_acknowledged(observation):
    env = Env(observation, fail=True)
    client = Client({})
    gateway = NativeGateway(env, client, Log())
    with pytest.raises(RuntimeError):
        gateway.take_action({})
    assert env.steps == 1
    assert [name for name, _ in client.calls] == ["before_action"]


def test_gateway_adds_no_environment_call_and_acknowledges_on_the_next_observation(observation):
    env = Env(observation)
    client = Client({})
    gateway = NativeGateway(env, client, Log())
    gateway.take_action({})
    assert (env.steps, env.ends, env.reads) == (1, 0, 0)  # no is_episode_end and no get_obs of its own
    assert [name for name, _ in client.calls] == ["before_action"]
    with pytest.raises(RuntimeError, match="acknowledged"):
        gateway.take_action({})  # the official loop reads an observation between two steps
    gateway.get_obs()  # ... and that post-step observation acknowledges the step
    assert [name for name, _ in client.calls] == ["before_action", "after_action"]
    assert client.calls[-1][1]["obs"]["terminal"] is False
    assert "SECRET" not in json.dumps(client.calls[-1][1], default=lambda x: x.tolist())
    gateway.take_action({})
    gateway.finish()  # once the loop has ended: the last step, with the final observation
    assert [name for name, _ in client.calls][-2:] == ["before_action", "after_action"]
    assert (env.steps, env.ends, env.reads) == (2, 0, 2)


class ScoringEnv:
    """A task env whose is_episode_end scores the state when called and latches the verdict, as RoboDojo's does
    (ee67a14 eval_env.py); success holds only while x == 2, and steps past the limit or the end are no-ops."""

    def __init__(self, observation, limit):
        self.obs, self.limit, self.calls = observation, limit, []
        self.x = self.steps = 0
        self.ended, self.success = False, None

    def is_episode_end(self):
        self.calls.append("is_episode_end")
        if not self.ended and (self.x == 2 or self.steps >= self.limit):
            self.ended, self.success = True, self.x == 2
        return self.ended

    def get_obs(self):
        self.calls.append("get_obs")
        return copy.deepcopy(self.obs)

    def take_action(self, action):
        self.calls.append("take_action")
        if self.steps < self.limit and not self.ended:
            self.steps += 1
            self.x += 1


def test_gateway_drives_the_environment_exactly_as_the_official_loop(tmp_path, monkeypatch, observation):
    """A transient mid-chunk success (x == 2 at step 2 of a 3-step chunk) is never judged by the official loop, which
    checks the end between chunks only; through OEH it must not be judged either, and the tail past the step limit
    (5, inside the second chunk) runs as the official loop submits it."""
    official = _official_loop(monkeypatch)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))
    direct = ScoringEnv(observation, limit=5)
    official.eval_one_episode(direct, Client({}))
    through_oeh = ScoringEnv(observation, limit=5)
    client = Client({})
    eval_one_episode(through_oeh, client)
    assert through_oeh.calls == direct.calls + ["get_obs"]  # plus the observation that acknowledges the last step
    assert (direct.success, through_oeh.success) == (False, False)
    assert (direct.steps, through_oeh.steps) == (5, 5)
    names = [name for name, _ in client.calls]
    assert names.count("before_action") == names.count("after_action") == direct.calls.count("take_action") == 6


def _official_loop(monkeypatch):
    repo = Path(__file__).resolve().parents[3]
    fixture = repo / "python/oeh-eval/tests/fixtures/xpolicylab_openwam_deploy.py"
    for name in ("XPolicyLab", "XPolicyLab.policy", "XPolicyLab.policy.OpenWAM"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    spec = importlib.util.spec_from_file_location("XPolicyLab.policy.OpenWAM.deploy", fixture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    return module


def test_official_episode_loop_uses_gateway_and_materializes_observations(tmp_path, monkeypatch, observation):
    repo = Path(__file__).resolve().parents[3]
    fixture = repo / "python/oeh-eval/tests/fixtures/xpolicylab_openwam_deploy.py"
    for name in ("XPolicyLab", "XPolicyLab.policy", "XPolicyLab.policy.OpenWAM"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    spec = importlib.util.spec_from_file_location("XPolicyLab.policy.OpenWAM.deploy", fixture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))
    env = Env(observation)
    client = Client({}, chunk=1)  # one step: the loop's end check follows it
    eval_one_episode(env, client)
    assert env.steps == 1
    assert [name for name, _ in client.calls] == ["reset", "update_obs", "get_action", "before_action",
                                                "after_action", "close_episode", "drain_events"]
    assert b"SECRET" not in encoded(client.calls[1][1]["obs"])
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert any(row["kind"] == "observation" for row in events)
    # Three camera frames as lossless PNG (oeh_eval.record.lossless_png), four state arrays as .npy, all slices of
    # the attempt's one observation pack, named by the storage events that follow each observation.
    observation = next(row for row in events if row["kind"] == "observation")["payload"]
    files = observation_files(observation, stored_locations(events))
    assert sorted(item.get("format", "npy") for item in files) == ["npy"] * 4 + ["png"] * 3
    assert all(item["stored"] for item in files)  # no retention policy in the environment: everything is kept
    assert [path.name for path in (tmp_path / "policy-observations").iterdir()] == ["observations.pack"]
    assert all(sha_bytes(observation_bytes(tmp_path, item)) == observation_file_sha(item) for item in files)
    assert events[-1]["kind"] == "evidence_retention"  # the gateway closed the evidence log after the episode


def test_encoded_camera_bytes_reach_model_once_and_are_recorded_exactly(tmp_path, monkeypatch, observation):
    repo = Path(__file__).resolve().parents[3]
    fixture = repo / "python/oeh-eval/tests/fixtures/xpolicylab_openwam_deploy.py"
    for name in ("XPolicyLab", "XPolicyLab.policy", "XPolicyLab.policy.OpenWAM"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    spec = importlib.util.spec_from_file_location("XPolicyLab.policy.OpenWAM.deploy", fixture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))
    encoded_image = b"official-encoded-camera-payload"
    observation["vision"]["cam_head"]["color"] = encoded_image
    client = Client({}, chunk=1)

    eval_one_episode(Env(observation), client)

    assert client.calls[1][1]["obs"]["vision"]["cam_head"]["color"] == encoded_image
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len([event for event in events if event["kind"] == "observation"]) == 1
    observation = next(event for event in events if event["kind"] == "observation")["payload"]
    attachments = [item for item in observation_files(observation, stored_locations(events))
                   if item.get("kind") == "encoded_bytes"]
    assert len(attachments) == 1
    assert observation_bytes(tmp_path, attachments[0]) == encoded_image


class DrainClient(Client):
    """Hands back one runtime event per drain, numbered, so the tests see when and in which order drains happen."""

    def __init__(self, action, *, fail_drain=False):
        super().__init__(action)
        self.drains = 0
        self.fail_drain = fail_drain

    def call(self, func_name, obs=None):
        if func_name == "drain_events":
            self.calls.append((func_name, {"obs": obs}))
            if self.fail_drain:
                raise ConnectionError("connection reset while sending the drain")
            self.drains += 1
            return [{"kind": "runtime_event", "payload": {"drain": self.drains}}]
        return super().call(func_name, obs)


def test_runtime_events_drain_once_per_chunk_of_acknowledged_steps(observation):
    log = Log()
    client = DrainClient({})
    gateway = NativeGateway(Env(observation), client, log, drain_every=2)
    for _ in range(5):
        gateway.take_action({})
        gateway.get_obs()  # acknowledges the step
    drained = [payload["drain"] for kind, payload in log.events if kind == "runtime_event"]
    assert drained == [1, 2]  # after acknowledged steps 2 and 4, not after 1, 3 or 5
    names = [name for name, _ in client.calls]
    assert names.count("after_action") == 5 and names.count("drain_events") == 2
    # every drain follows the acknowledgement that completed its chunk
    assert names[names.index("drain_events") - 1] == "after_action"


def test_a_failed_final_drain_is_recorded_and_keeps_the_native_result(tmp_path, monkeypatch, observation):
    """L13: the official loop finished, so its native result stands; the lost drain is a recorded cleanup failure."""
    _official_loop(monkeypatch)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))
    env = ScoringEnv(observation, limit=2)
    eval_one_episode(env, DrainClient({}, fail_drain=True))  # returns instead of raising
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert {"kind": "cleanup_failure", "payload": {"stage": "drain_events", "error": "ConnectionError"}} in [
        {"kind": row["kind"], "payload": row["payload"]} for row in rows]
    assert env.steps == 2


def test_a_failed_periodic_drain_is_recorded_and_the_episode_goes_on(observation):
    """Review 2026-09-28 (e9): a drain moves evidence, it is not control; its failure ends no episode."""
    log = Log()
    client = DrainClient({}, fail_drain=True)
    gateway = NativeGateway(Env(observation), client, log, drain_every=2)
    for _ in range(5):
        gateway.take_action({})
        gateway.get_obs()  # acknowledges the step; the drains after steps 2 and 4 fail
    names = [name for name, _ in client.calls]
    assert names.count("after_action") == 5 and names.count("drain_events") == 2
    assert [payload for kind, payload in log.events if kind == "cleanup_failure"] == [
        {"stage": "periodic_drain", "error": "ConnectionError"}] * 2


class HungClient(Client):
    """A policy server that died after the episode: the named call never returns (XPolicyLab's client reconnecting)."""

    def __init__(self, action, *, hang, fail=()):
        super().__init__(action)
        self.hang, self.fail = hang, set(fail)
        self.release = __import__("threading").Event()

    def call(self, func_name, obs=None):
        if func_name == self.hang:
            self.calls.append((func_name, {"obs": obs}))
            self.release.wait(10)
            return None
        if func_name in self.fail:
            self.calls.append((func_name, {"obs": obs}))
            raise ConnectionError("policy server gone")
        return super().call(func_name, obs)


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_hung_cleanup_call_is_bounded_and_the_episode_returns(tmp_path, monkeypatch, observation):
    """Harness audit ATTR-1: a cleanup RPC that never returns used to outlive the evaluator's watch and lose the native
    result. It is abandoned after CLEANUP_SECONDS, the later ones are skipped, and eval_one_episode returns."""
    import oeh_policy.deploy as deploy
    _official_loop(monkeypatch)
    monkeypatch.setattr(deploy, "CLEANUP_SECONDS", 0.2)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))
    client = HungClient({}, hang="close_episode")
    env = ScoringEnv(observation, limit=2)
    try:
        eval_one_episode(env, client)
    finally:
        client.release.set()
    rows = _rows(tmp_path / "events.jsonl")
    kinds = [row["kind"] for row in rows]
    assert kinds.count(deploy.EPISODE_ENDED) == 1
    assert rows[kinds.index(deploy.EPISODE_ENDED)]["payload"] == {"native_submissions": env.calls.count("take_action")}
    failures = [row["payload"] for row in rows if row["kind"] == "cleanup_failure"]
    assert failures == [{"stage": "close_episode", "error": "timeout", "seconds": 0.2},
                        {"stage": "drain_events", "error": "skipped", "detail": "close_episode did not return"}]
    assert "drain_events" not in [name for name, _ in client.calls]


def test_a_failed_final_acknowledgement_is_recorded_not_raised(tmp_path, monkeypatch, observation):
    """ATTR-1: finish() re-raised, so the official episode's native result went with it."""
    import oeh_policy.deploy as deploy
    _official_loop(monkeypatch)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))
    client = HungClient({}, hang=None, fail={"after_action"})
    gateway_steps = ScoringEnv(observation, limit=1)
    client.chunk = 1
    eval_one_episode(gateway_steps, client)  # returns
    rows = _rows(tmp_path / "events.jsonl")
    assert {"stage": "final_acknowledgement", "error": "ConnectionError"} in [
        row["payload"] for row in rows if row["kind"] == "cleanup_failure"]
    assert deploy.EPISODE_ENDED in [row["kind"] for row in rows]
    names = [name for name, _ in client.calls]
    assert names[-2:] == ["close_episode", "drain_events"]


def test_the_final_observation_is_read_on_the_official_loops_thread(tmp_path, monkeypatch, observation):
    """Review on PR #10: finish() read env.get_obs() inside the bounded cleanup thread, which can be abandoned while
    it is still in the simulator. The final observation is read on the official loop's thread; only the RPC to the
    OEH runtime runs bounded, and a failing read is recorded, not raised."""
    import threading

    import oeh_policy.deploy as deploy
    _official_loop(monkeypatch)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "events.jsonl"))

    class Watched(ScoringEnv):
        threads = []

        def get_obs(self):
            self.threads.append(threading.current_thread())
            return super().get_obs()

    env = Watched(observation, limit=2)
    eval_one_episode(env, HungClient({}, hang=None))
    assert env.threads and set(env.threads) == {threading.current_thread()}

    reads = len(env.threads)  # the same episode again; its last read is the final observation

    class Broken(ScoringEnv):
        def get_obs(self):
            if self.calls.count("get_obs") == reads - 1:
                raise RuntimeError("simulator gone")
            return super().get_obs()

    (tmp_path / "broken").mkdir()
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "broken" / "events.jsonl"))
    eval_one_episode(Broken(observation, limit=2), HungClient({}, hang=None))  # returns
    rows = _rows(tmp_path / "broken" / "events.jsonl")
    assert {"stage": "final_observation", "error": "RuntimeError"} in [
        row["payload"] for row in rows if row["kind"] == "cleanup_failure"]
    assert deploy.EPISODE_ENDED in [row["kind"] for row in rows]


def test_the_runtime_cannot_claim_the_episode_ended(observation):
    """Only the gateway writes official_episode_ended; a drained runtime event of that kind is refused."""
    import oeh_policy.deploy as deploy

    class Claims(Client):
        def call(self, func_name, obs=None):
            if func_name == "drain_events":
                return [{"kind": deploy.EPISODE_ENDED, "payload": {}}]
            return super().call(func_name, obs)

    log = Log()
    with pytest.raises(ValueError, match="reserved"):
        NativeGateway(Env(observation), Claims({}), log).drain()
    assert log.events == []
