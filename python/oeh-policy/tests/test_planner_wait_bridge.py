"""Production WAIT client + unchanged official loop, no Kernel/API/GPU.

The native environment and RPC peer are explicit substitutes. Runtime/Model
persistent-future and live Kernel coverage belong to the separate runtime suite.
"""
import copy
import hashlib
import json
from pathlib import Path
import concurrent.futures
import asyncio
import threading
from types import SimpleNamespace

import pytest

from oeh_eval.direct_bridge import ModelClientProxy
from oeh_policy.cli import OFFICIAL_DEPLOY_SHA256
from oeh_policy.contracts import digest
from oeh_policy.deploy import eval_one_episode
from oeh_policy.planner_wait import PROTOCOL, WaitAwareClient
from oeh_policy.model import Model
from oeh_policy import planner_wait
from test_deploy import Env, Log, _official_loop


def identity():
    return {"configuration_sha256": "a"*64,
            "planner_wait": {"protocol": PROTOCOL, "poll_seconds": 20,
                             "episode_id": "episode-a"}}


def expected():
    return {"protocol": PROTOCOL, "episode_id": "episode-a",
            "configuration_sha256": "a"*64}


def waiting(**changes):
    return [{"oeh_control": {**expected(), "state": "waiting", "native_step": 0, **changes}}]


class Peer:
    def __init__(self, replies=(), *, reset_identity=None, acknowledgement=None):
        self.replies = list(replies)
        self.reset_identity = identity() if reset_identity is None else reset_identity
        self.acknowledgement = acknowledgement
        self.calls = []

    def call(self, *args, **kwargs):
        method = kwargs.get("func_name") or (args[0] if args else None)
        self.calls.append((method, copy.deepcopy(kwargs)))
        if method == "reset":
            if isinstance(self.reset_identity, BaseException): raise self.reset_identity
            return copy.deepcopy(self.reset_identity)
        if method == "planner_wait_ready":
            if isinstance(self.acknowledgement, BaseException): raise self.acknowledgement
            if self.acknowledgement is not None: return copy.deepcopy(self.acknowledgement)
            return {**kwargs["obs"], "ready": True}
        if method == "get_action":
            result = self.replies.pop(0)
            if isinstance(result, BaseException): raise result
            return copy.deepcopy(result)
        if method == "before_action":
            return {"action_sha256": digest(kwargs["obs"]), "trace_id": "synthetic"}
        if method == "drain_events": return []


def client(peer):
    log = Log()
    return WaitAwareClient(ModelClientProxy(peer, log), control=peer, log=log), log


def methods(peer):
    return [name for name, _ in peer.calls]


def test_twenty_five_wait_replies_leave_native_and_observation_unchanged(monkeypatch, observation):
    official = _official_loop(monkeypatch)
    path = Path(__file__).resolve().parents[3]/"python/oeh-eval/tests/fixtures/xpolicylab_openwam_deploy.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == OFFICIAL_DEPLOY_SHA256
    row = copy.deepcopy(observation["state"])
    row.pop("native_success")
    peer = Peer([waiting() for _ in range(25)]+[[row]])
    proxy, log = client(peer)
    env = Env(observation)
    official.eval_one_episode(env, proxy)
    assert (env.steps, env.reads, env.ends) == (1, 1, 2)
    assert methods(peer).count("update_obs") == 1
    assert methods(peer).count("get_action") == 26
    assert methods(peer).count("planner_wait_ready") == 1
    control = [payload for kind,payload in log.events if kind == "planner_wait_poll"]
    assert len(control) == 25
    assert all(p["native_rows"] == 0 and p["llm_calls"] == 0 and p["native_step"] == 0 for p in control)
    rpc = [payload for kind,payload in log.events if kind == "model_call"]
    assert len([p for p in rpc if p["method"] == "get_action"]) == 26


def test_legacy_peer_needs_no_extra_handshake_rpc():
    peer = Peer([[{"legacy": "row"}]], reset_identity={"legacy": "metadata"})
    proxy, log = client(peer)
    assert proxy.call(func_name="reset") == {"legacy": "metadata"}
    assert proxy.call(func_name="get_action") == [{"legacy": "row"}]
    assert methods(peer) == ["reset", "get_action"]
    assert not any(kind.startswith("planner_wait") for kind,_ in log.events)


def test_wait_before_handshake_is_never_forwarded_as_native():
    peer = Peer([waiting()]); proxy, _ = client(peer)
    with pytest.raises(ValueError, match="unnegotiated"):
        proxy.call(func_name="get_action")
    assert methods(peer) == ["get_action"]


@pytest.mark.parametrize("prefix", [0, 2])
def test_unknown_rpc_result_is_not_implicitly_polled_again(prefix):
    peer = Peer([waiting() for _ in range(prefix)]+[TimeoutError("delivery unknown"), []])
    proxy, log = client(peer); proxy.call(func_name="reset")
    with pytest.raises(TimeoutError, match="unknown"):
        proxy.call(func_name="get_action")
    assert methods(peer).count("get_action") == prefix+1
    assert len(peer.replies) == 1
    assert len([kind for kind,_ in log.events if kind == "planner_wait_poll"]) == prefix


@pytest.mark.parametrize("change", [
    {"episode_id": "other"}, {"configuration_sha256": "b"*64},
    {"protocol": "other"}, {"state": "finished"}, {"native_step": -1},
    {"native_step": True}, {"native_step": 1.0}, {"extra": "unknown"}])
def test_wait_response_identity_and_strict_fields_are_checked(change):
    peer = Peer([waiting(**change), []]); proxy, _ = client(peer)
    proxy.call(func_name="reset")
    with pytest.raises(ValueError, match="mismatch"):
        proxy.call(func_name="get_action")
    assert methods(peer).count("get_action") == 1


@pytest.mark.parametrize("malformed", [
    {"oeh_control": {"state": "waiting"}},
    [{"oeh_control": {"state": "waiting"}}, {"left_ee_pose": [0]*7}],
    [{"oeh_control": {"state": "waiting"}, "left_ee_pose": [0]*7}],
    [{"oeh_control": None}]])
def test_mixed_or_malformed_control_replies_fail_closed(malformed):
    peer = Peer([malformed]); proxy, _ = client(peer)
    proxy.call(func_name="reset")
    with pytest.raises(ValueError): proxy.call(func_name="get_action")
    assert methods(peer).count("get_action") == 1


@pytest.mark.parametrize("modify", [
    lambda x: x["planner_wait"].update(protocol="other"),
    lambda x: x["planner_wait"].update(poll_seconds=True),
    lambda x: x["planner_wait"].update(poll_seconds=float("nan")),
    lambda x: x["planner_wait"].update(poll_seconds=31),
    lambda x: x["planner_wait"].update(episode_id=""),
    lambda x: x["planner_wait"].update(extra="unknown"),
    lambda x: x.update(configuration_sha256="z"*64)])
def test_invalid_reset_identity_does_not_trigger_ready_or_poll(modify):
    data = identity(); modify(data)
    peer = Peer(reset_identity=data); proxy, _ = client(peer)
    with pytest.raises(ValueError, match="identity"):
        proxy.call(func_name="reset")
    assert methods(peer) == ["reset"]
    assert proxy.expected is None


@pytest.mark.parametrize("ack", [
    {**expected(), "ready": 1}, {**expected(), "ready": False},
    {**expected(), "ready": True, "extra": "x"},
    {**expected(), "episode_id": "other", "ready": True},
    ConnectionError("handshake delivery unknown")])
def test_handshake_must_be_exact_and_failure_is_not_retried(ack):
    peer = Peer(acknowledgement=ack); proxy, _ = client(peer)
    with pytest.raises((ValueError, ConnectionError)):
        proxy.call(func_name="reset")
    assert methods(peer) == ["reset", "planner_wait_ready"]
    assert proxy.expected is None


def test_unknown_reset_clears_previous_authorization_before_delivery():
    peer = Peer([waiting()]); proxy, _ = client(peer)
    proxy.call(func_name="reset")
    assert proxy.expected == expected()
    peer.reset_identity = TimeoutError("reset delivery unknown")
    with pytest.raises(TimeoutError): proxy.call(func_name="reset")
    assert proxy.expected is None
    with pytest.raises(ValueError): proxy.call(func_name="get_action")
    assert methods(peer).count("get_action") == 1


def test_empty_rows_do_not_acquire_a_new_finish_or_judge_meaning():
    peer = Peer([[]]); proxy, log = client(peer)
    proxy.call(func_name="reset")
    assert proxy.call(func_name="get_action") == []
    assert methods(peer).count("get_action") == 1
    assert not any(kind == "planner_wait_poll" for kind,_ in log.events)


def test_failed_poll_exits_through_actual_deploy_cleanup_without_native_replay(tmp_path, monkeypatch, observation):
    _official_loop(monkeypatch)
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path/"events.jsonl"))
    peer = Peer([waiting(), ConnectionError("poll disconnected"), []])
    env = Env(observation)
    with pytest.raises(ConnectionError, match="disconnected"):
        eval_one_episode(env, peer)
    assert env.steps == 0 and env.reads == 1
    names = methods(peer)
    assert names.count("planner_wait_ready") == 1
    assert names.count("get_action") == 2
    assert "before_action" not in names and "after_action" not in names
    assert names[-2:] == ["close_episode", "drain_events"]
    close = [params for name,params in peer.calls if name == "close_episode"]
    assert close == [{"func_name": "close_episode", "obs": {"reason": "runner_failed"}}]
    events = [json.loads(line) for line in (tmp_path/"events.jsonl").read_text().splitlines()]
    assert not any(e["kind"] == "official_episode_ended" for e in events)
    assert len([e for e in events if e["kind"] == "planner_wait_poll"]) == 1


@pytest.mark.parametrize("close_when", ["before_poll", "during_delivery", "deadline_completion_race"])
def test_ready_rows_are_not_delivered_after_runtime_close_begins(close_when):
    """Deterministic close-race cut, before gate.stop cleanup has completed."""
    model = Model.__new__(Model)
    model.cfg = {"mode": "planner", "review": {"idle_wait": {"protocol": PROTOCOL, "poll_seconds": .01}}}
    model.loop = SimpleNamespace(is_closed=lambda: False)
    model.runtime = SimpleNamespace(closed=close_when == "before_poll",
                                    gate=SimpleNamespace(stopped=False, step=0))
    planner_wait.initialize(model)
    model._planner_wait_confirmed = True
    future = concurrent.futures.Future()
    future.set_result([{"real": "already admitted rows"}])
    original = future.result
    if close_when == "during_delivery":
        def deliver(timeout=None):
            # Runtime.close marks closed immediately; gate.stop is performed
            # later by its async cleanup. Another thread may hit this cut.
            model.runtime.closed = True
            return original(timeout)
        future.result = deliver
    elif close_when == "deadline_completion_race":
        calls = []
        def deadline_cut(timeout=None):
            calls.append(1)
            model.runtime.closed = True
            if len(calls) == 1:
                # The poll wait elapsed just before another thread completed
                # the future; done() is now true in the TimeoutError handler.
                raise concurrent.futures.TimeoutError()
            return original(timeout)
        future.result = deadline_cut
    model._planner_wait_future = future
    with pytest.raises(RuntimeError, match="closed"):
        model.get_action()


def test_actual_model_rows_lost_by_rpc_are_not_repolled_or_regenerated():
    """Actual Model.poll/WaitAwareClient; admitted rows are a synthetic stand-in."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    gate = SimpleNamespace(step=0, pending=None, stopped=False)
    generated = []
    async def get_action():
        if gate.pending is not None:
            raise RuntimeError("pending rows cannot be regenerated")
        generated.append(1)
        gate.pending = [{"real": "admitted synthetic row"}]
        return gate.pending
    model = Model.__new__(Model)
    model.cfg = {"mode": "planner", "review": {"idle_wait": {"protocol": PROTOCOL, "poll_seconds": .1}}}
    model.loop = loop
    model.runtime = SimpleNamespace(get_action=get_action, closed=False, gate=gate,
        observation=None, episode_id="episode-a", identity={"configuration_sha256": "a"*64})
    planner_wait.initialize(model)
    class LostDeliveryPeer(Peer):
        wait_replies = 0
        lost_row_replies = 0
        def call(self, *args, **kwargs):
            name = kwargs.get("func_name") or (args[0] if args else None)
            if name == "planner_wait_ready":
                self.calls.append((name, copy.deepcopy(kwargs)))
                return model.planner_wait_ready(kwargs["obs"])
            if name == "get_action":
                self.calls.append((name, copy.deepcopy(kwargs)))
                rows = model.get_action()
                if isinstance(rows, list) and len(rows) == 1 and "oeh_control" in rows[0]:
                    self.wait_replies += 1
                    return rows
                assert rows == gate.pending  # Real rows were consumed from the future.
                self.lost_row_replies += 1
                raise ConnectionError("real rows delivery unknown")
            return super().call(*args, **kwargs)
    peer = LostDeliveryPeer(); proxy, _ = client(peer)
    try:
        proxy.call(func_name="reset")
        with pytest.raises(ConnectionError, match="delivery unknown"):
            proxy.call(func_name="get_action")
        assert methods(peer).count("get_action") == peer.wait_replies+1
        assert peer.lost_row_replies == 1
        assert len(generated) == 1 and gate.step == 0 and gate.pending is not None
        assert model._planner_wait_future is None
        # A new RPC would fail at the existing lifecycle boundary, not make
        # another model decision or replay the missing response as motion.
        with pytest.raises(RuntimeError, match="cannot be regenerated"):
            model.get_action()
        assert len(generated) == 1 and gate.step == 0
    finally:
        planner_wait.cancel(model)
        async def settle():
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        asyncio.run_coroutine_threadsafe(settle(), loop).result(timeout=2)
        loop.call_soon_threadsafe(loop.stop); thread.join(timeout=2)
        assert not thread.is_alive()
        loop.close()
