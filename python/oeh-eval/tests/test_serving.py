"""`compute.serving`: what the card says, what preflight checks against the running shared service, the lease a
launcher holds, and what the attempt keeps (the `serving` event, the runtime-config entry, net wall time)."""
import asyncio
import json
import threading
import time

import pytest

from oeh_eval import runtime_config, serving
from oeh_eval.shared_openwam import Ledger, OfficialFlavor, SharedServer
from test_shared_openwam import WIRE, FakeEngine, FakePolicyServer

L40S = {"name": "NVIDIA L40S", "driver_version": "580.126.20", "memory": "46068 MiB", "uuid": "GPU-1", "index": 0}
VIEW = {"ckpt_dir": "/ckpt", "ckpt_name": "c", "device": "cuda", "deploy_config": "/deploy.yaml",
        "deploy_config_sha256": "d" * 64, "deploy_cfg": {}, "server_args": {"denoise_steps": 10, "overrides": []}}
EXPECTED = {"ckpt_dir": "/ckpt", "ckpt_name": "c", "device": "cuda", "deploy_config": "/deploy.yaml",
            "deploy_config_sha256": "d" * 64, "server_args": {"denoise_steps": 10, "overrides": []}}


def compute(root, **changes):
    layout = {"mode": "shared", "sessions_per_gpu": 2, "manifest_root": str(root), **changes.pop("serving", {})}
    return {"concurrency": 2, "policy_gpu": 0, "env_gpu": 0, "policy_gpu_model": "NVIDIA L40S",
            "driver_version": "580.126.20", "serving": layout, **changes}


def test_old_cards_stay_exclusive_and_shared_cards_are_checked_key_by_key(tmp_path):
    assert serving.static_issues({"concurrency": 1}, "official") == []
    assert serving.block({"concurrency": 1}) == {"mode": "exclusive"} and not serving.is_shared({})
    assert "concurrency must be 1" in serving.static_issues({"concurrency": 2}, "official")[0]
    assert serving.static_issues({"concurrency": 1, "serving": {"mode": "exclusive"}}, "official") == []
    assert serving.static_issues(compute(tmp_path), "official") == []
    assert serving.static_issues(compute(tmp_path, serving={"flavor": "official"}), "official") == []
    wrong = serving.static_issues(compute(tmp_path, serving={"flavor": "official"}), "xpolicylab")
    assert "flavor must be 'xpolicylab'" in wrong[0]
    problems = serving.static_issues(compute("relative", serving={"sessions_per_gpu": 0}, concurrency=0), "official")
    assert len(problems) == 3
    assert "mode must be one of" in serving.static_issues({"serving": {"mode": "pooled"}}, "official")[0]
    assert "needs" in serving.static_issues(compute(tmp_path, serving={"port": 9000}), "official")[0]


def running(tmp_path, *, identity=None, sessions=2, host="pod-a", manifest=None, advertise=None):
    """A fake shared service on free ports with its manifest where preflight looks (or at `manifest`); returns
    (server, stop)."""
    shared = SharedServer(OfficialFlavor(FakePolicyServer(FakeEngine(0.01), {"horizon": 2}), WIRE), sessions,
                          Ledger(None), identity={"server_view": VIEW, "gpu": L40S, **(identity or {})})
    loop, stop = asyncio.new_event_loop(), {}

    def run():
        asyncio.set_event_loop(loop)
        stop["event"] = asyncio.Event()
        loop.run_until_complete(shared.serve("127.0.0.1", 0, stop["event"],
                                             manifest=manifest or tmp_path / host / "gpu0.json",
                                             advertise=advertise))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert shared.ready.wait(5)

    def finish():
        loop.call_soon_threadsafe(stop["event"].set)
        thread.join(5)
    return shared, finish


def test_preflight_reads_the_hosts_manifest_pings_the_service_and_compares_its_identity(tmp_path):
    pytest.importorskip("websockets")
    assert "does not exist" in serving.live_issues(compute(tmp_path), EXPECTED, "official", hostname="pod-a")[0]
    shared, finish = running(tmp_path)
    try:
        assert serving.live_issues(compute(tmp_path), EXPECTED, "official", hostname="pod-a") == []
        frozen = {**EXPECTED, "server_args": {"denoise_steps": 20, "overrides": []}}
        problems = serving.live_issues(compute(tmp_path, serving={"sessions_per_gpu": 4}, driver_version="570"),
                                       frozen, "official", hostname="pod-a")
        text = " ".join(problems)
        assert "serves 2 sessions" in text and "denoise_steps" in text
        assert "driver 580.126.20" in text and len(problems) == 3
        # A spec that pins no driver (defaults.compute.driver_version: any) takes the service's, whatever it is.
        assert serving.live_issues(compute(tmp_path, driver_version="any"), EXPECTED, "official",
                                   hostname="pod-a") == []
        other = serving.live_issues(compute(tmp_path), frozen, "xpolicylab", hostname="pod-a")
        assert len(other) == 1 and "flavor is 'official'" in other[0]  # another flavor's engine is not compared
        manifest = tmp_path / "pod-a/gpu0.json"
        stale = json.loads(manifest.read_text())
        stale["service"]["service_id"] = "someone-else"
        manifest.write_text(json.dumps(stale))
        assert "not the one its manifest describes" in serving.live_issues(compute(tmp_path), EXPECTED, "official",
                                                                           hostname="pod-a")[0]
    finally:
        finish()
    gone = serving.live_issues(compute(tmp_path), EXPECTED, "official", hostname="pod-a")
    assert "does not exist" in gone[0]  # a stopped service removes its manifest


def test_a_pool_preflight_skips_a_dead_instance_while_another_is_healthy(tmp_path):
    pytest.importorskip("websockets")
    pool = compute(tmp_path, serving={"service_pool": "h100"})
    shared, finish = running(tmp_path, manifest=tmp_path / "h100/infer-gpu4-0.json")
    dead = tmp_path / "h100/infer-gpu4-1.json"
    try:
        alive = json.loads((tmp_path / "h100/infer-gpu4-0.json").read_text())
        dead.write_text(json.dumps({**alive, "service": {**alive["service"], "control_port": 9}}))  # being restarted
        assert serving.live_issues(pool, EXPECTED, "official") == []
        dead.write_text("{")  # half written: unreadable, skipped too
        assert serving.live_issues(pool, EXPECTED, "official") == []
        frozen = {**EXPECTED, "server_args": {"denoise_steps": 20, "overrides": []}}
        wrong = serving.live_issues(pool, frozen, "official")  # an answering instance with another identity counts
        assert any("denoise_steps" in issue and "infer-gpu4-0.json" in issue for issue in wrong)
        assert any("infer-gpu4-1.json" in issue for issue in wrong)  # and with none healthy the dead one is listed
    finally:
        finish()
    left = serving.live_issues(pool, EXPECTED, "official")  # none healthy: every instance's problem is reported
    assert left and all("infer-gpu4-1.json" in issue for issue in left)


def test_a_lease_holds_a_session_until_released_and_records_what_the_attempt_keeps(tmp_path):
    websockets = pytest.importorskip("websockets.sync.client")
    shared, finish = running(tmp_path, sessions=1)
    manifest = tmp_path / "pod-a/gpu0.json"
    try:
        with serving.Lease(manifest, "attempt-a") as lease:
            assert lease.port == shared.slots[0].port and lease.host == "127.0.0.1"
            with pytest.raises(RuntimeError, match="sessions_full"):
                serving.Lease(manifest, "attempt-b").acquire()
            with websockets.connect(f"ws://127.0.0.1:{lease.port}") as ws:
                for x in (1, 2, 3):
                    ws.send(json.dumps({"type": "obs", "x": x}))
                    assert json.loads(ws.recv())["type"] == "action"
        record = lease.record
        assert record["release"]["generates"] == 2 and record["lease"]["session"] == "attempt-a"
        assert record["identity_sha256"] == shared.identity_sha256 and record["release_error"] is None
        assert not shared.sessions
        path = serving.write_record(tmp_path, record)
        event = serving.summary(json.loads(path.read_text()), 100.0)
        queue = record["release"]["queue_ms_total"]
        assert event["net_wall_seconds"] == pytest.approx(100.0 - queue / 1000) and event["generates"] == 2
    finally:
        finish()


def test_a_lease_from_a_service_that_is_not_the_manifests_is_refused(tmp_path):
    pytest.importorskip("websockets")
    shared, finish = running(tmp_path)
    manifest = tmp_path / "pod-a/gpu0.json"
    try:
        stale = json.loads(manifest.read_text())
        stale["identity_sha256"] = "0" * 64
        manifest.write_text(json.dumps(stale))
        with pytest.raises(RuntimeError, match="not the one its manifest describes"):
            serving.Lease(manifest, "attempt-a").acquire()
    finally:
        finish()


def test_an_attempt_without_a_session_record_keeps_its_wall_time_and_no_net_time():
    event = serving.summary(None, 50.0)
    assert event["mode"] == "shared" and event["net_wall_seconds"] is None and event["wall_seconds"] == 50.0


def test_the_runtime_config_entry_follows_the_conditions_serving_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "policy-events.jsonl"))
    monkeypatch.setenv(runtime_config.EXPECTED_POLICY_ENV, json.dumps(EXPECTED))
    runtime_config.report_shared_session({"server_view": VIEW}, {"session": "a", "port": 9001})
    report = json.loads((tmp_path / runtime_config.POLICY_FILE).read_text())
    assert report["entry"] == "openwam_shared_session" and report["differences"] == []
    (tmp_path / runtime_config.ENV_FILE).write_text(json.dumps({"schema": runtime_config.SCHEMA, "argv": []}))
    _, issues, differences = runtime_config.load(tmp_path, {}, EXPECTED, "shared")
    assert not [i for i in issues if "OpenWAM" in i] and not [d for d in differences if "openwam" in d.lower()]
    _, issues, _ = runtime_config.load(tmp_path, {}, EXPECTED, "exclusive")
    assert any("expected 'openwam_server'" in issue for issue in issues)
    (tmp_path / runtime_config.POLICY_FILE).unlink()
    monkeypatch.setenv(runtime_config.EXPECTED_POLICY_ENV, json.dumps({**EXPECTED, "ckpt_name": "other"}))
    with pytest.raises(RuntimeError, match="differs from campaign"):
        runtime_config.report_shared_session({"server_view": VIEW}, {})


def test_clients_pass_only_the_options_the_installed_websockets_names(monkeypatch):
    """The pods carry websockets 12.0 (RoboDojo) and 13.1 (LIBERO): no `ping_interval` or `proxy` there, and an
    unknown option raises (12.0) or reaches socket.create_connection (13.x). From 15 on `proxy` is turned off."""
    client_module = pytest.importorskip("websockets.sync.client")
    from oeh_policy import openwam_protocol

    calls = []

    def v12(uri, *, sock=None, ssl_context=None, server_hostname=None, origin=None, extensions=None,
            subprotocols=None, additional_headers=None, user_agent_header=None, compression="deflate",
            open_timeout=10, close_timeout=10, max_size=2**20, logger=None, create_connection=None):
        calls.append(("v12", uri, open_timeout, close_timeout, max_size))
        raise ConnectionRefusedError

    def v16(uri, *, proxy=True, open_timeout=10, ping_interval=20, close_timeout=10, max_size=2**20, **kwargs):
        assert not kwargs, kwargs
        calls.append(("v16", uri, proxy, ping_interval, max_size))
        raise ConnectionRefusedError

    for fake in (v12, v16):
        monkeypatch.setattr(client_module, "connect", fake)
        for build in (openwam_protocol.ProtocolPolicyClient, openwam_protocol.XPolicyLabSessionClient):
            with pytest.raises(ConnectionRefusedError):
                build("ws://127.0.0.1:1")
        with pytest.raises(ConnectionRefusedError):
            serving._connect("ws://127.0.0.1:2", 5)
    xpl = openwam_protocol.XPOLICYLAB_MAX_MESSAGE_BYTES
    mib = openwam_protocol.MAX_MESSAGE_BYTES
    assert calls == [("v12", "ws://127.0.0.1:1", 30, 10, mib), ("v12", "ws://127.0.0.1:1", 30, 10, xpl),
                     ("v12", "ws://127.0.0.1:2", 5, 5, None),
                     ("v16", "ws://127.0.0.1:1", None, None, mib), ("v16", "ws://127.0.0.1:1", None, None, xpl),
                     ("v16", "ws://127.0.0.1:2", None, None, None)]


def test_the_protocol_client_gives_the_oeh_boundary_the_official_servers_methods(tmp_path):
    websockets = pytest.importorskip("websockets.sync.client")
    from oeh_policy.openwam_protocol import ProtocolError, ProtocolPolicyClient
    from test_shared_openwam import solo

    shared, finish = running(tmp_path)
    shared.ledger = Ledger(tmp_path / "ledger")
    try:
        with serving.Lease(tmp_path / "pod-a/gpu0.json", "attempt-a") as lease:
            client = ProtocolPolicyClient(f"ws://{lease.host}:{lease.port}")
            assert client._ckpt_contract() == {"representation": "eef"}
            client.reset()
            got = [client.predict({"x": x})["action"] for x in (1, 2, 3)]
            assert got == solo([1, 2, 3])  # the same actions as the official server in process
            timing = client.take_timing()
            assert (timing["calls"], timing["generates"]) == (3, 2) and timing["gpu_ms"] > 0
            traces = timing["transport"]
            assert len(traces) == 5 and all(t["stage"] == "completed" for t in traces)
            request_id = traces[-1]["request_id"]
            for _ in range(250):  # the service logs reply_sent once send() returns: the client may read the ledger first
                rows = [json.loads(x) for x in (tmp_path / "ledger/_service-events.jsonl").read_text().splitlines()]
                kinds = {r["kind"] for r in rows if r["payload"].get("request_id") == request_id}
                if "reply_sent" in kinds:
                    break
                time.sleep(0.02)
            assert kinds >= {"request_received", "dispatch_started", "dispatch_finished", "reply_ready", "reply_sent"}
            assert client.take_timing()["calls"] == 0
            with pytest.raises(ProtocolError, match="obs_validation_error"):
                client.predict({})
            client.shutdown()
        unleased = ProtocolPolicyClient(f"ws://127.0.0.1:{shared.slots[1].port}")
        with pytest.raises(ProtocolError, match="session_not_leased"):
            unleased.predict({"x": 1})
        unleased.shutdown()
    finally:
        finish()


H100 = {**L40S, "name": "NVIDIA H100 80GB HBM3", "driver_version": "570.86.15"}


def pooled(root, **changes):
    """A simulator pod's condition leasing from the inference pool `infer` (RTX PRO 6000 runners, H100 services)."""
    gpus = {"policy_gpu_model": "NVIDIA H100 80GB HBM3", "driver_version": "any",
            "env_gpu_model": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
    return compute(root, serving={"service_pool": "infer", **changes.pop("serving", {})}, **{**gpus, **changes})


def test_a_pool_is_a_name_and_its_manifests_live_in_one_directory_whatever_the_runners_host(tmp_path):
    assert serving.static_issues(pooled(tmp_path), "xpolicylab") == [] and serving.is_remote(pooled(tmp_path))
    assert not serving.is_remote(compute(tmp_path))
    bad = serving.static_issues(pooled(tmp_path, serving={"service_pool": "pod-1.runpod.internal:8000"}), "official")
    assert "service_pool must be a name" in bad[0]
    assert serving.manifest_path(serving.block(pooled(tmp_path)), 3, "sim-pod") == tmp_path / "infer"
    assert serving.instance_manifest(serving.block(pooled(tmp_path)), 1, 2, "infer-pod") == \
        tmp_path / "infer/infer-pod-gpu1-2.json"
    with pytest.raises(ValueError, match="service_pool"):
        serving.instance_manifest(serving.block(compute(tmp_path)), 0, 1)
    assert "no shared OpenWAM service in pool infer" in serving.live_issues(pooled(tmp_path), EXPECTED, "official")[0]


def test_a_host_scoped_pool_is_one_pods_own_directory_and_freezes_one_gpu_model(tmp_path):
    from oeh_eval.matrix import config_compute

    local = compute(tmp_path, serving={"service_pool": "multigpu", "pool_scope": "host"})
    assert serving.static_issues(local, "xpolicylab") == [] and not serving.is_remote(local)
    assert serving.host_scoped(serving.block(local)) and not serving.host_scoped(serving.block(pooled(tmp_path)))
    assert serving.manifest_path(serving.block(local), 3, "pod-a") == tmp_path / "multigpu/pod-a"
    assert serving.instance_manifest(serving.block(local), 1, 2, "pod-a") == tmp_path / "multigpu/pod-a/pod-a-gpu1-2.json"
    for bad in ({"pool_scope": "host"}, {"service_pool": "multigpu", "pool_scope": "rack"}):
        layout = {key: value for key, value in serving.block(local).items() if key not in ("service_pool", "pool_scope")}
        assert any("pool_scope must be one of" in issue
                   for issue in serving.static_issues({**local, "serving": {**layout, **bad}}, "xpolicylab"))
    assert "no shared OpenWAM service in pool multigpu" in serving.live_issues(local, EXPECTED, "official",
                                                                               hostname="pod-a")[0]
    # The services share the runners' pod: unlike a network pool, the simulator's GPU model must be the policy's.
    split = {**local, "policy_gpu_model": "NVIDIA H100 80GB HBM3", "env_gpu_model": "NVIDIA L40S"}
    with pytest.raises(ValueError, match="do not freeze one GPU model"):
        config_compute({"conditions": {"a": {"compute": split}}})


def test_a_pool_lease_takes_the_least_loaded_instance_and_skips_full_or_dead_ones(tmp_path):
    pytest.importorskip("websockets")
    pool = tmp_path / "infer"
    first, finish_first = running(tmp_path, sessions=1, manifest=pool / "infer-a-gpu0-0.json", advertise="127.0.0.1",
                                  identity={"gpu": H100})
    second, finish_second = running(tmp_path, sessions=2, manifest=pool / "infer-a-gpu0-1.json",
                                    advertise="127.0.0.1", identity={"gpu": H100})
    dead = pool / "infer-b-gpu0-0.json"  # a pod that went away without removing its manifest
    stale = json.loads((pool / "infer-a-gpu0-0.json").read_text())
    stale["service"]["control_port"] = 1
    dead.write_text(json.dumps(stale))
    try:
        assert json.loads((pool / "infer-a-gpu0-0.json").read_text())["service"]["host"] == "127.0.0.1"
        leases = [serving.Lease(pool, f"attempt-{i}").acquire() for i in range(3)]
        served = sorted(lease.leased_manifest.name for lease in leases)
        assert served == ["infer-a-gpu0-0.json", "infer-a-gpu0-1.json", "infer-a-gpu0-1.json"]
        assert all(any(t["manifest"] == str(dead) for t in lease.tried) for lease in leases)
        assert leases[0].record["manifest"] == str(leases[0].leased_manifest)
        with pytest.raises(RuntimeError, match="no instance of pool infer leased a session"):
            serving.Lease(pool, "attempt-3").acquire()
        for lease in leases:
            lease.release()
        assert not first.sessions and not second.sessions
        # Preflight checks every instance of the pool against the H100 the spec froze for the policy; the dead pod
        # is skipped because infer-a-gpu0-1 is healthy, as a lease skips it.
        issues = serving.live_issues(pooled(tmp_path), EXPECTED, "official")
        assert issues == ["infer/infer-a-gpu0-0.json: the shared service serves 1 sessions, the condition freezes "
                          "sessions_per_gpu 2"]
        dead.unlink()
        assert serving.live_issues(pooled(tmp_path, serving={"sessions_per_gpu": 1}), EXPECTED, "official") == \
            ["infer/infer-a-gpu0-1.json: the shared service serves 2 sessions, the condition freezes "
             "sessions_per_gpu 1"]
        l40s = pooled(tmp_path, policy_gpu_model="NVIDIA L40S", serving={"sessions_per_gpu": 1})
        wrong_gpu = serving.live_issues(l40s, EXPECTED, "official")
        assert sum("runs on NVIDIA H100" in issue for issue in wrong_gpu) == 2
    finally:
        finish_first()
        finish_second()


def test_split_gpus_are_one_host_identity_only_with_a_pool(tmp_path):
    from oeh_eval.compute import compute_check
    from oeh_eval.matrix import config_compute

    sim = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    split = {"conditions": {"a": {"compute": pooled(tmp_path)}, "b": {"compute": pooled(tmp_path)}}}
    assert config_compute(split) == {"gpu_model": sim, "driver_version": "any"}
    local = {"conditions": {"a": {"compute": {**pooled(tmp_path), "serving": {"mode": "exclusive"}}}}}
    with pytest.raises(ValueError, match="do not freeze one GPU model"):
        config_compute(local)
    observed = {"gpu_model": sim, "driver_version": "580.95.05"}
    assert compute_check(pooled(tmp_path), observed) == "matched"
    assert compute_check(compute(tmp_path), {"gpu_model": "NVIDIA L40S", "driver_version": "580.126.20"}) == "matched"


def test_advertised_host_reads_the_pod_id_from_pid_1_when_the_shell_lacks_it(monkeypatch):
    # An ssh or tmux shell on a RunPod pod has no RUNPOD_POD_ID; PID 1's environment does (seen 2026-10-08).
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    monkeypatch.setattr(serving, "_init_environment", lambda: {"RUNPOD_POD_ID": "qm3c7i5vlqj0nc"})
    assert serving.advertised_host() == "qm3c7i5vlqj0nc.runpod.internal"
    monkeypatch.setattr(serving, "_init_environment", lambda: {})
    assert serving.advertised_host() == serving.socket.gethostname()
    monkeypatch.setenv("RUNPOD_POD_ID", "own")
    assert serving.advertised_host() == "own.runpod.internal"


def test_idle_lease_survives_missing_pongs_without_replaying_requests(tmp_path, monkeypatch):
    """Reproduce lease revocation with an accelerated old keepalive, then use the fixed control client."""
    from websockets.asyncio.server import ServerConnection, serve
    from websockets.frames import Opcode
    from websockets.sync import client as sync_client
    from websockets.exceptions import ConnectionClosed
    from test_shared_openwam import shared

    class DropPong(ServerConnection):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            send=self.protocol.send_frame
            self.protocol.send_frame=lambda frame:None if frame.opcode == Opcode.PONG else send(frame)

    original=sync_client.connect
    def accelerated(uri, *, max_size=None, open_timeout=1, close_timeout=1, proxy=None, ping_interval=.02):
        return original(uri,max_size=max_size,open_timeout=open_timeout,close_timeout=close_timeout,
                        proxy=proxy,ping_interval=ping_interval,ping_timeout=.02)
    monkeypatch.setattr(sync_client,'connect',accelerated)

    async def run():
        service=shared(tmp_path,max_sessions=1)
        async with serve(service.control,'127.0.0.1',0,create_connection=DropPong,ping_interval=None) as server:
            port=server.sockets[0].getsockname()[1];service.slots[0].port=port+1
            url=f'ws://127.0.0.1:{port}'
            def old():
                with accelerated(url) as ws:
                    ws.send(json.dumps({'type':'lease','attempt':'old'}))
                    assert json.loads(ws.recv(timeout=1))['type']=='lease_ack'
                    with pytest.raises(ConnectionClosed):ws.recv(timeout=1)
            await asyncio.to_thread(old)
            for _ in range(100):
                if not service.sessions:break
                await asyncio.sleep(.01)
            assert not service.sessions
            def fixed():
                with serving._connect(url,1) as ws:
                    ws.send(json.dumps({'type':'lease','attempt':'fixed'}))
                    assert json.loads(ws.recv(timeout=1))['type']=='lease_ack'
                    time.sleep(.12)
                    ws.send(json.dumps({'type':'ping'}))
                    assert json.loads(ws.recv(timeout=1))['sessions']['open']==1
                    ws.send(json.dumps({'type':'release'}))
                    assert json.loads(ws.recv(timeout=1))['type']=='release_ack'
            await asyncio.to_thread(fixed)
        rows=[json.loads(line) for line in (tmp_path/'ledger/_service-events.jsonl').read_text().splitlines()]
        assert any(r['kind']=='releasing' and r['payload']['session']=='old'
                   and r['payload']['reason']=='control_connection_ended' for r in rows)
        assert any(r['kind']=='released' and r['payload']['session']=='fixed'
                   and r['payload']['reason']=='client_release' for r in rows)
    import time
    asyncio.run(run())
