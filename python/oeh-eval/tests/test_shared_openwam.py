"""The shared OpenWAM service keeps each attempt's episode its own while the engine is shared.

The fake official module mirrors OpenWAM-Official a8992b6's serving path: `PolicyServer(engine, cfg)` builds one
`WAMPolicy` whose sync executor keeps an action buffer and regenerates only when it is empty, `reset` clears it,
and the wire constants are the official ones. The fake engine's chunk depends only on the request, as the real
one's does (fixed per-request seed, DiT cache reset per call), it fails if two calls ever overlap, and it records
the thread each call ran on.
"""
import asyncio
import collections
import json
import threading
import time
import types

import pytest

from oeh_eval.shared_openwam import (EngineThread, Ledger, OfficialFlavor, QueuedEngine, Refused, SharedServer,
                                     identity_sha256, install)


class ObsValidationError(ValueError):
    pass


class FakeEngine:
    def __init__(self, delay=0.02):
        self.delay, self.busy, self.calls, self.threads = delay, threading.Lock(), [], []
        self.architecture = types.SimpleNamespace(repr_contract={"representation": "eef"})

    def generate(self, conditions):
        if not self.busy.acquire(blocking=False):
            raise AssertionError("two engine calls overlapped")
        try:
            obs = conditions["observation"]
            self.calls.append(obs["x"])
            self.threads.append(threading.get_ident())
            time.sleep(obs.get("delay", self.delay))
            return {"actions": [[obs["x"], row] for row in range(4)]}
        finally:
            self.busy.release()


class FakePolicyServer:
    def __init__(self, engine, cfg):
        self.engine, self.cfg, self._policy, self.shut = engine, cfg, None, False

    def _init_policy(self):
        if self._policy is None:
            self._policy = collections.deque()

    def _ckpt_contract(self):
        return dict(self.engine.architecture.repr_contract)

    def predict(self, obs):
        self._init_policy()
        start = time.monotonic()
        if "x" not in obs:
            raise ObsValidationError("missing x")
        if not self._policy:
            self._policy.extend(self.engine.generate({"observation": obs})["actions"][:self.cfg["horizon"]])
        return {"action": self._policy.popleft(), "step": 1, "latency_ms": (time.monotonic() - start) * 1000}

    def reset(self):
        if self._policy is not None:
            self._policy.clear()

    def shutdown(self):
        self.shut = True


WIRE = types.SimpleNamespace(OBS="obs", RESET="reset", PING="ping", ACTION="action", RESET_ACK="reset_ack",
                             PONG="pong", ERROR="error", ERR_UNKNOWN_TYPE="unknown_message_type",
                             ERR_OBS_VALIDATION="obs_validation_error", ERR_INTERNAL="internal_error",
                             MAX_MESSAGE_BYTES=32 * 1024 * 1024, ObsValidationError=ObsValidationError)


def shared(tmp_path, max_sessions=4, delay=0.02, identity=None):
    official = FakePolicyServer(FakeEngine(delay), {"horizon": 2})
    return SharedServer(OfficialFlavor(official, WIRE), max_sessions, Ledger(tmp_path / "ledger"), identity=identity)


def solo(xs):
    server = FakePolicyServer(FakeEngine(0), {"horizon": 2})
    return [server.predict({"x": x})["action"] for x in xs]


def ledger(tmp_path, session):
    return [json.loads(line) for line in (tmp_path / "ledger" / f"{session}.jsonl").read_text().splitlines()]


def obs(x, **extra):
    return {"type": "obs", "x": x, **extra}


def test_interleaved_sessions_get_what_each_would_get_alone_and_replies_carry_engine_time(tmp_path):
    s = shared(tmp_path)
    a, b = s.lease("attempt-a"), s.lease("attempt-b")
    got_a, got_b = [], []
    for step in range(6):
        got_a.append(s._run(a, obs(10 + step)))
        got_b.append(s._run(b, obs(20 + step)))
    assert [r["action"] for r in got_a] == solo(range(10, 16)) and [r["action"] for r in got_b] == solo(range(20, 26))
    assert [r["generated"] for r in got_a] == [True, False] * 3
    assert all(r["gpu_ms"] >= 15 for r in got_a[::2]) and all(r["gpu_ms"] == r["queue_ms"] == 0 for r in got_a[1::2])
    assert s._run(a, {"type": "reset"}) == {"type": "reset_ack"}  # one session's reset leaves the other alone
    assert s._run(b, obs(99))["action"] == solo([20, 21, 22, 23, 24, 25, 99])[-1]
    rows = ledger(tmp_path, "attempt-a")
    assert [r["call"] for r in rows] == [1, 2, 3] and rows[0]["schema"] == "oeh.shared_openwam.call.v2"
    assert set(rows[0]) >= {"method", "queued", "started", "ended", "queue_ms", "gpu_ms"}


def test_every_generate_runs_on_the_one_engine_thread_one_at_a_time_in_arrival_order(tmp_path):
    s = shared(tmp_path, max_sessions=4, delay=0.05)
    sessions = [s.lease(f"attempt-{i}") for i in range(4)]
    barrier, replies = threading.Barrier(4), {}

    def episode(i):
        barrier.wait()
        replies[i] = s._run(sessions[i], obs(i))

    threads = [threading.Thread(target=episode, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    engine = s.flavor.engine
    assert set(engine.threads) == {s.worker.thread.ident}
    records = sorted((r for i in range(4) for r in ledger(tmp_path, f"attempt-{i}")), key=lambda r: r["started"])
    assert all(later["started"] >= earlier["ended"] for earlier, later in zip(records, records[1:]))
    assert all(r["gpu_ms"] >= 45 for r in records)
    assert [r["queued"] for r in records] == sorted(r["queued"] for r in records)  # FIFO
    # Four simultaneous requests: the last one waited for the three before it, and its reply says so.
    assert max(r["queue_ms"] for r in replies.values()) >= 3 * 45


def test_popping_the_buffer_does_not_wait_for_another_sessions_generate(tmp_path):
    s = shared(tmp_path, delay=0.0)
    a, b = s.lease("attempt-a"), s.lease("attempt-b")
    s._run(b, obs(1))  # b's buffer now holds one more action
    slow = threading.Thread(target=s._run, args=(a, obs(2, delay=0.5)))
    slow.start()
    time.sleep(0.05)  # a's generate is on the engine thread now
    start = time.monotonic()
    popped = s._run(b, obs(3))
    elapsed = time.monotonic() - start
    slow.join()
    assert popped["action"] == [1, 1] and not popped["generated"] and elapsed < 0.2


def test_the_engine_thread_hands_back_errors_and_refuses_calls_from_itself():
    worker = EngineThread()

    def boom():
        raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        worker.run(boom)
    with pytest.raises(RuntimeError, match="wait for itself"):
        worker.run(lambda: worker.run(lambda: 1))
    assert worker.run(lambda: 7)[0] == 7


def test_a_session_sees_the_engine_attributes_unchanged():
    engine = FakeEngine(0)
    queued = QueuedEngine(engine, EngineThread(), Ledger(None), "x")
    assert queued.architecture is engine.architecture


def test_leases_are_refused_when_full_duplicate_or_malformed_and_release_frees_the_port(tmp_path):
    s = shared(tmp_path, max_sessions=2)
    a = s.lease("attempt-a")
    for attempt, holder, code in [("attempt-a", "attempt", "session_open"), ("bad id!", "attempt", "bad_request"),
                                  (None, "attempt", "bad_request"), ("attempt-z", "cat", "bad_request")]:
        with pytest.raises(Refused) as refused:
            s.lease(attempt, holder)
        assert refused.value.code == code
    b = s.lease("robot-1", "robot")
    with pytest.raises(Refused) as refused:
        s.lease("attempt-c")
    assert refused.value.code == "sessions_full"
    s._run(a, obs(1))
    summary = asyncio.run(s.release(a))
    assert a.server.shut and summary["generates"] == 1 and summary["messages"] == 1 and summary["holder"] == "attempt"
    c = s.lease("attempt-c")
    assert c.slot is a.slot and c.server is not a.server and s.sessions.keys() == {"robot-1", "attempt-c"}
    assert b.holder == "robot"


def test_a_long_execution_id_leases_and_writes_its_ledger(tmp_path):
    # The longest LIBERO-Plus formal attempt id (136 characters) plus the execution nonce, and the 240 limit itself.
    s = shared(tmp_path, max_sessions=2)
    long_id = "oeheval-" + "x" * 128 + ".r0123abcd"
    s._run(s.lease(long_id), obs(1))
    assert ledger(tmp_path, long_id)
    with pytest.raises(Refused) as refused:
        s.lease("y" * 241)
    assert refused.value.code == "bad_request"


def test_the_identity_hash_ignores_what_changes_on_every_start(tmp_path):
    first, second = shared(tmp_path, identity={"server_sha256": "s"}), shared(tmp_path, identity={"server_sha256": "s"})
    assert first.identity_sha256 == second.identity_sha256 == identity_sha256(first.identity)
    assert first.service_id != second.service_id
    assert first.identity["flavor"] == "official" and first.identity["max_sessions"] == 4
    assert shared(tmp_path, max_sessions=3, identity={"server_sha256": "s"}).identity_sha256 != first.identity_sha256


async def started(s, stop, **options):
    task = asyncio.create_task(s.serve("127.0.0.1", 0, stop, **options))
    for _ in range(500):
        if s.ready.is_set() or task.done():
            break
        await asyncio.sleep(0.01)
    if task.done():
        await task
    return task


async def ask(ws, message):
    await ws.send(json.dumps(message))
    return json.loads(await ws.recv())


def test_over_the_wire_a_lease_is_a_port_and_a_reconnect_keeps_the_episode(tmp_path):
    websockets = pytest.importorskip("websockets")
    s, manifest = shared(tmp_path, max_sessions=2, identity={"server_sha256": "s"}), tmp_path / "serving/gpu0.json"

    async def run():
        stop = asyncio.Event()
        task = await started(s, stop, manifest=manifest)
        written = json.loads(manifest.read_text())
        out = {"manifest": written}
        control_url = f"ws://127.0.0.1:{s.control_port}"
        async with websockets.connect(control_url) as control:
            out["pong"] = await ask(control, {"type": "ping"})
            lease = out["lease"] = await ask(control, {"type": "lease", "attempt": "attempt-a"})
            out["again"] = await ask(control, {"type": "lease", "attempt": "attempt-b"})
            session_url = f"ws://127.0.0.1:{lease['port']}"
            async with websockets.connect(session_url) as ws:
                out["first"] = [await ask(ws, m) for m in [{"type": "ping"}, {"type": "reset"}, obs(1),
                                                           {"type": "obs"}, {"type": "nope"}]]
            async with websockets.connect(session_url) as ws:  # the official client's one reconnect
                out["after_reconnect"] = await ask(ws, obs(2))
            free = next(port for port in s.pong()["sessions"]["ports"] if port != lease["port"])
            async with websockets.connect(f"ws://127.0.0.1:{free}") as ws:
                out["unleased"] = [await ask(ws, {"type": "ping"}), await ask(ws, obs(1))]
            out["release"] = await ask(control, {"type": "release"})
            out["open_after_release"] = len(s.sessions)
        stop.set()
        await task
        return out

    out = asyncio.run(run())
    pong, lease = out["pong"], out["lease"]
    assert pong["identity_sha256"] == s.identity_sha256 == lease["identity_sha256"] == out["manifest"]["identity_sha256"]
    assert pong["sessions"] == {"open": 0, "max": 2, "ports": out["manifest"]["service"]["session_ports"]}
    assert lease["type"] == "lease_ack" and lease["session"] == "attempt-a" and lease["port"] in pong["sessions"]["ports"]
    assert out["again"]["code"] == "already_leased"
    first = out["first"]
    assert first[0] == {"type": "pong", "representation": "eef"} and first[1] == {"type": "reset_ack"}
    assert first[2]["type"] == "action" and first[2]["action"] == [1, 0] and first[2]["generated"]
    assert first[2]["latency_ms"] >= first[2]["gpu_ms"] > 0
    assert first[3]["code"] == "obs_validation_error" and first[4]["code"] == "unknown_message_type"
    # The buffer survived the reconnect: the second action of x=1's chunk, no new generate.
    assert out["after_reconnect"]["action"] == [1, 1] and not out["after_reconnect"]["generated"]
    assert out["unleased"][0] == {"type": "pong", "representation": "eef"}
    assert out["unleased"][1]["code"] == "session_not_leased"
    assert out["release"]["type"] == "release_ack" and out["release"]["generates"] == 1
    assert out["open_after_release"] == 0 and not manifest.exists()


def test_a_dropped_control_connection_frees_its_session_and_a_full_service_says_so(tmp_path):
    websockets = pytest.importorskip("websockets")
    s = shared(tmp_path, max_sessions=1)

    async def run():
        stop = asyncio.Event()
        task = await started(s, stop)
        url = f"ws://127.0.0.1:{s.control_port}"
        async with websockets.connect(url) as first:
            lease = await ask(first, {"type": "lease", "attempt": "attempt-a"})
            server = s.sessions["attempt-a"].server
            async with websockets.connect(f"ws://127.0.0.1:{lease['port']}") as ws:
                await ask(ws, obs(1))
                async with websockets.connect(url) as second:
                    full = await ask(second, {"type": "lease", "attempt": "attempt-b"})
        for _ in range(200):  # the first control connection is gone (an attempt killed at its wall)
            if not s.sessions:
                break
            await asyncio.sleep(0.01)
        freed = not s.sessions and server.shut
        async with websockets.connect(url) as third:
            after = await ask(third, {"type": "lease", "attempt": "attempt-b"})
        stop.set()
        await task
        return full, freed, after, lease

    full, freed, after, lease = asyncio.run(run())
    assert full["type"] == "error" and full["code"] == "sessions_full"
    assert freed and after["type"] == "lease_ack" and after["port"] == lease["port"]


def test_warm_up_runs_on_the_engine_thread_before_the_ports_open(tmp_path):
    pytest.importorskip("websockets")
    s, manifest = shared(tmp_path), tmp_path / "gpu0.json"

    async def run():
        stop = asyncio.Event()
        task = await started(s, stop, manifest=manifest, warmup=obs(5))
        written = json.loads(manifest.read_text())
        stop.set()
        await task
        return written

    written = asyncio.run(run())
    assert s.flavor.engine.calls == [5] and s.flavor.engine.threads == [s.worker.thread.ident]
    assert written["service"]["warmup"]["generates"] == 1 and written["service"]["control_port"] == s.control_port
    with pytest.raises(RuntimeError, match="warm-up did not produce an action"):
        asyncio.run(shared(tmp_path).serve("127.0.0.1", 0, asyncio.Event(), warmup={"type": "obs"}))


def test_install_loads_the_engine_once_and_records_what_the_build_received(tmp_path):
    import argparse

    built = []
    module = types.SimpleNamespace(**vars(WIRE), PolicyServer=FakePolicyServer)

    def build_server_from_config(cfg, ckpt_dir, device="cuda", ckpt_name=None):
        built.append((ckpt_dir, device, ckpt_name))
        return FakePolicyServer(FakeEngine(0), cfg)

    def build_argparser():
        parser = argparse.ArgumentParser()
        for flag in ("--config", "--ckpt-dir", "--ckpt-name", "--device", "--host", "--port", "--denoise-steps"):
            parser.add_argument(flag)
        parser.add_argument("overrides", nargs="*")
        return parser

    module.build_server_from_config, module._build_argparser = build_server_from_config, build_argparser
    argv = ["--ckpt-dir", str(tmp_path), "--ckpt-name", "c", "--device", "cuda:0", "--host", "0.0.0.0",
            "--port", "9000", "--denoise-steps", "10"]
    install(module, 3, Ledger(None), argv=argv, identity={"server_sha256": "s"})
    server = module.build_server_from_config(cfg={"horizon": 2}, ckpt_dir=str(tmp_path), device="cuda:0",
                                             ckpt_name="c")
    assert built == [(str(tmp_path), "cuda:0", "c")]
    assert server.run.__qualname__.startswith("install.")
    identity = server.shared.identity
    assert identity["server_sha256"] == "s" and identity["max_sessions"] == 3
    view = identity["server_view"]
    assert "host" not in view and "port" not in view and view["server_args"]["denoise_steps"] == "10"
    assert view["ckpt_name"] == "c" and view["device"] == "cuda:0"


def test_the_xpolicylab_command_without_official_arguments_starts_the_service(tmp_path, monkeypatch):
    # serving.py appends `--` only for the official flavor, so RoboDojo's service command has none (2026-10-08 pod).
    import oeh_eval.shared_openwam as module

    seen = {}
    monkeypatch.setattr(module, "gpu_identity", lambda index: {"index": index})
    monkeypatch.setattr(module, "build_xpolicylab", lambda cfg, n, ledger, **kw: seen.update(cfg=cfg, n=n) or "srv")
    monkeypatch.setattr(module, "serve_until_stopped", lambda shared, host, port, **kw: seen.update(
        shared=shared, host=host, port=port, advertise=kw["advertise"]))
    module.main(["--flavor", "xpolicylab", "--model-cfg", '{"ckpt_dir": "x"}', "--port", "18848",
                 "--max-sessions", "16", "--ledger", str(tmp_path / "ledger"), "--gpu", "0",
                 "--host", "0.0.0.0", "--advertise", "pod.runpod.internal"])
    assert seen == {"cfg": {"ckpt_dir": "x"}, "n": 16, "shared": "srv", "host": "0.0.0.0", "port": 18848,
                    "advertise": "pod.runpod.internal"}
    with pytest.raises(SystemExit):  # official arguments are still refused for this flavor
        module.main(["--flavor", "xpolicylab", "--model-cfg", "{}", "--port", "1", "--max-sessions", "1",
                     "--", "--x"])
