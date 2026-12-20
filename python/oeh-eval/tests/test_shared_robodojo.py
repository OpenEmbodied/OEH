"""RoboDojo on a shared OpenWAM service: XPolicyLab's official adapter (fa431ec, unmodified) in process against the
same adapter whose engine is a session of the xpolicylab-flavor service, and the campaign wiring around it."""
import asyncio
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

import xpolicylab_world as world
from oeh_eval import serving
from oeh_eval.shared_openwam import Ledger, OfficialFlavor, SharedServer, build_xpolicylab

pytest.importorskip("websockets")


def run(shared, root, host="pod-a", manifest=None):
    """Serve `shared` on free ports with its manifest at <root>/<host>/gpu0.json (or `manifest`); returns finish()."""
    loop, stop = asyncio.new_event_loop(), {}

    def serve():
        asyncio.set_event_loop(loop)
        stop["event"] = asyncio.Event()
        loop.run_until_complete(shared.serve("127.0.0.1", 0, stop["event"],
                                             manifest=manifest or root / host / "gpu0.json"))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    assert shared.ready.wait(10)

    def finish():
        loop.call_soon_threadsafe(stop["event"].set)
        thread.join(10)
    return finish


@pytest.fixture
def xpl(tmp_path, monkeypatch):
    built = world.build(tmp_path / "w", delay=0.05)
    built["module"] = world.activate(built, monkeypatch)
    yield built
    world.forget()


def same_chunks(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a.keys() == b.keys()
        for key in a:
            assert a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key]), key


def test_the_remote_adapter_returns_the_official_adapters_actions_exactly(xpl, tmp_path):
    from oeh_policy.openwam_protocol import remote_xpolicylab_model

    Model = xpl["module"].Model
    in_process = Model(dict(xpl["model_cfg"]))
    shared = build_xpolicylab(dict(xpl["model_cfg"]), 2, Ledger(tmp_path / "ledger"))
    finish = run(shared, tmp_path / "serving")
    try:
        with serving.Lease(tmp_path / "serving/pod-a/gpu0.json", "attempt-a") as lease:
            remote = remote_xpolicylab_model(Model)(dict(xpl["model_cfg"]), f"ws://{lease.host}:{lease.port}")
            assert remote.replan_steps == in_process.replan_steps == 4  # the engine's inference horizon
            for step in range(3):
                for model in (in_process, remote):
                    model.reset()
                    model.update_obs(world.observation(step))
                same_chunks(in_process.get_action(), remote.get_action())
            timing = remote.take_serving_timing()
            assert (timing["calls"], timing["generates"]) == (3, 3) and timing["gpu_ms"] > 0
            cut = remote_xpolicylab_model(Model)({**xpl["model_cfg"], "replan_steps": 2},
                                                 f"ws://{lease.host}:{lease.port}")
            cut.update_obs(world.observation(0))
            assert len(cut.get_action()) == 2  # the client's own replan_steps first, as in process
        assert lease.record["release"]["generates"] == 4
    finally:
        finish()
    # The service built its Model with the correctness-first overrides (the fake engine refuses a DiT cache) and
    # ran every generate on its one engine thread.
    engine_threads = set(type(shared.flavor.engine).threads) - {threading.main_thread().name}
    assert engine_threads == {"openwam-engine"}


def test_two_sessions_share_the_engine_and_each_gets_its_own_actions(xpl, tmp_path):
    from oeh_policy.openwam_protocol import remote_xpolicylab_model

    Model = xpl["module"].Model
    in_process = Model(dict(xpl["model_cfg"]))
    expected = {}
    for step in (1, 2):
        in_process.update_obs(world.observation(step))
        expected[step] = in_process.get_action()
    shared = build_xpolicylab(dict(xpl["model_cfg"]), 2, Ledger(tmp_path / "ledger"))
    finish = run(shared, tmp_path / "serving")
    got, timings = {}, {}
    try:
        def attempt(step):
            with serving.Lease(tmp_path / "serving/pod-a/gpu0.json", f"attempt-{step}") as lease:
                remote = remote_xpolicylab_model(Model)(dict(xpl["model_cfg"]), f"ws://{lease.host}:{lease.port}")
                for _ in range(3):
                    remote.update_obs(world.observation(step))
                    got[step] = remote.get_action()
                timings[step] = remote.take_serving_timing()

        threads = [threading.Thread(target=attempt, args=(step,)) for step in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
    finally:
        finish()
    for step in (1, 2):
        same_chunks(expected[step], got[step])
    assert sum(t["queue_ms"] for t in timings.values()) > 0  # one engine: one session waited for the other
    assert sorted(p.name for p in (tmp_path / "ledger").iterdir()) == ["_service-events.jsonl", "attempt-1.jsonl", "attempt-2.jsonl"]


def test_a_remote_adapter_refuses_an_official_flavor_session(xpl, tmp_path):
    from oeh_policy.openwam_protocol import ProtocolError, remote_xpolicylab_model
    from test_shared_openwam import WIRE, FakeEngine, FakePolicyServer

    shared = SharedServer(OfficialFlavor(FakePolicyServer(FakeEngine(0.0), {"horizon": 2}), WIRE), 1, Ledger(None))
    finish = run(shared, tmp_path / "serving")
    try:
        with serving.Lease(tmp_path / "serving/pod-a/gpu0.json", "attempt-a") as lease:
            with pytest.raises(ProtocolError, match="not 'xpolicylab'"):
                remote_xpolicylab_model(xpl["module"].Model)(dict(xpl["model_cfg"]), f"ws://{lease.host}:{lease.port}")
            with pytest.raises(ValueError, match="dummy policy"):
                remote_xpolicylab_model(xpl["module"].Model)({**xpl["model_cfg"], "allow_dummy_policy": "true"},
                                                             f"ws://{lease.host}:{lease.port}")
    finally:
        finish()


def test_the_services_identity_is_what_a_robodojo_campaign_freezes(xpl, tmp_path):
    from oeh_eval.record import sha_file

    shared = build_xpolicylab(dict(xpl["model_cfg"]), 4, Ledger(None),
                              identity={"gpu": {"name": "NVIDIA L40S", "driver_version": "580.126.20"}})
    view = shared.identity["xpolicylab_view"]
    expected = {"ckpt_dir": str(xpl["checkpoint"].resolve()), "openwam_root": str(xpl["source"].resolve()),
                "openwam_deploy_config": str(xpl["deploy_config"].resolve()),
                "deploy_config_sha256": sha_file(xpl["deploy_config"]), "model_module": world.MODEL_MODULE,
                "model_sha256": sha_file(world.FIXTURE), "env_cfg_type": "arx_x5", "action_type": "ee"}
    assert {key: view[key] for key in expected} == expected
    layout = {"mode": "shared", "sessions_per_gpu": 4, "manifest_root": str(tmp_path)}
    compute = {"policy_gpu_model": "NVIDIA L40S", "driver_version": "580.126.20", "serving": layout}
    assert serving.identity_issues(shared.identity, layout, compute, expected, "xpolicylab") == []
    other = serving.identity_issues(shared.identity, layout, compute, {**expected, "ckpt_dir": "/elsewhere"},
                                    "xpolicylab")
    assert len(other) == 1 and "ckpt_dir" in other[0]


def test_the_shared_direct_adapter_runs_the_official_adapter_on_the_leased_session(xpl, tmp_path, monkeypatch):
    from oeh_eval.install import SHARED_NAME, direct_adapter_issues, install_direct_adapter
    from oeh_policy.openwam_protocol import SESSION_ENV

    official = xpl["xpolicylab"] / "policy/OpenWAM"
    for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh"):
        (official / name).write_text("# official fixture\n")
    (official / "deploy.py").write_bytes((Path(__file__).parent / "fixtures/xpolicylab_openwam_deploy.py").read_bytes())
    adapter = install_direct_adapter(xpl["xpolicylab"], shared=True)
    assert adapter.name == SHARED_NAME
    assert f"policy_name: {SHARED_NAME}\neval_batch: false" in (adapter / "deploy.yml").read_text()
    assert direct_adapter_issues(adapter, shared=True) == []
    assert "must use installed OEHEvalOpenWAM adapter" in direct_adapter_issues(adapter)[0]
    in_process = xpl["module"].Model(dict(xpl["model_cfg"]))
    in_process.update_obs(world.observation(5))
    expected = in_process.get_action()
    shared = build_xpolicylab(dict(xpl["model_cfg"]), 1, Ledger(None))
    finish = run(shared, tmp_path / "serving")
    try:
        with serving.Lease(tmp_path / "serving/pod-a/gpu0.json", "attempt-a") as lease:
            monkeypatch.setenv(SESSION_ENV, f"ws://{lease.host}:{lease.port}")
            monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "attempt/policy-events.jsonl"))
            module = importlib.import_module(f"XPolicyLab.policy.{SHARED_NAME}.model")
            model = module.Model(dict(xpl["model_cfg"]))
            model.update_obs(world.observation(5))
            same_chunks(expected, model.get_action())
    finally:
        finish()
    report = json.loads((tmp_path / "attempt/runtime-config-policy.json").read_text())
    assert report["entry"] == "openwam_model" and report["constructor_args"]["ckpt_dir"] == xpl["model_cfg"]["ckpt_dir"]


def launch(tmp_path, manifest, *command):
    env = {**os.environ, "OEH_EVAL_EVENTS": str(tmp_path / "attempt/policy-events.jsonl")}
    (tmp_path / "attempt").mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-m", "oeh_eval.robodojo_launch", "--manifest", str(manifest),
                           "--attempt", "attempt-a", "--", *command], env=env, capture_output=True, text=True,
                          timeout=60)


def test_the_launcher_hands_the_manifest_to_the_policy_process_which_leases_and_records(xpl, tmp_path):
    from oeh_policy.openwam_protocol import ATTEMPT_ENV, MANIFEST_ENV

    shared = build_xpolicylab(dict(xpl["model_cfg"]), 1, Ledger(None))
    finish = run(shared, tmp_path / "serving")
    try:
        manifest = tmp_path / "serving/pod-a/gpu0.json"
        # The policy process: leases from the manifest the launcher names, and records; its exit releases.
        policy = ("import os, pathlib; from oeh_policy.openwam_protocol import *; "
                  f"lease = SessionLease(pathlib.Path(os.environ[{MANIFEST_ENV!r}]), os.environ[{ATTEMPT_ENV!r}], "
                  "record_dir=record_dir_from_env()); lease.acquire(); lease.write_record(); "
                  "print(lease.address); assert os.environ.get('OEH_OPENWAM_SESSION') is None")
        done = launch(tmp_path, manifest, sys.executable, "-c", policy)
        assert done.returncode == 0, done.stdout + done.stderr
        assert f"ws://127.0.0.1:{shared.slots[0].port}" in done.stdout
        record = json.loads((tmp_path / "attempt" / serving.SESSION_FILE).read_text())
        assert record["lease"]["session"] == "attempt-a" and record["holder"] == "policy_process"
        assert record["release"]["generates"] == 0 and record["recoveries"] == []  # released at the process's exit
        assert not shared.sessions
        assert "0 generates" in done.stdout  # the launcher reports what the process recorded
        # A runner that never leased: the launcher records why, the campaign reads it as no session.
        (tmp_path / "attempt" / serving.SESSION_FILE).unlink()
        failed = launch(tmp_path, manifest, sys.executable, "-c", "raise SystemExit(3)")
        assert failed.returncode == 3 and not shared.sessions
        record = json.loads((tmp_path / "attempt" / serving.SESSION_FILE).read_text())
        assert record["lease"] is None and "recorded no shared OpenWAM session" in record["error"]
        assert serving.summary(record, 1.0)["session"] is None
    finally:
        finish()


class _Model:
    """What the xpolicylab flavor uses of a loaded official Model, for the campaign test (its runner is faked)."""

    def __init__(self, engine):
        self._engine, self.replan_steps, self._wam_policy = engine, 4, self

    def _conditions(self, payload):
        return payload

    @staticmethod
    def _project_binary_dims(actions):
        return actions


@pytest.mark.parametrize("pool", [None, "infer", "host"])
def test_a_shared_robodojo_campaign_leases_a_session_per_attempt_and_seals_it(tmp_path, pool, monkeypatch):
    import socket
    import unittest

    import test_robodojo
    from oeh_eval import compute
    from oeh_eval.campaign import run_campaign
    from oeh_eval.install import install_direct_adapter
    from oeh_eval.robodojo import RoboDojoConfig
    from oeh_eval.shared_openwam import XPolicyLabFlavor

    case = unittest.TestCase()
    test_robodojo.RoboDojoIntegrationTest.setUp(case)
    try:
        configs = case.xpl / "policy/OpenWAM/OpenWAM/configs"
        configs.mkdir(parents=True)
        (configs / "deploy.yaml").write_text("inference: {}\n")
        shared_dir = install_direct_adapter(case.xpl, shared=True)
        config = json.loads(case.config_path.read_text())
        layout = {"mode": "shared", "sessions_per_gpu": 2, "manifest_root": str(tmp_path / "serving")}
        if pool == "host":  # a multi-GPU pod's own pool: services on some GPUs, this runner bound to GPU 1
            layout.update(service_pool="multigpu", pool_scope="host")
            monkeypatch.setenv(compute.RUNNER_GPU_ENV, "1")
        elif pool:  # the services on an inference pod of the pool, the runners on this host
            layout["service_pool"] = pool
        for condition in config["conditions"].values():
            condition["compute"].update(concurrency=2, serving=layout)
            if condition["policy"]["kind"] == "openwam_direct":
                condition["policy"]["dir"] = str(shared_dir)
        case.config_path.write_text(json.dumps(config))
        loaded = RoboDojoConfig.load(case.config_path)
        scenario = loaded.make_scenario()
        condition = loaded.conditions[test_robodojo.CONDITIONS[0]]
        command = serving.service_command(case.config_path, hostname="pod-a")
        argv = command["argv"]
        assert argv[argv.index("--flavor") + 1] == "xpolicylab" and "--" not in argv
        model_cfg = json.loads(argv[argv.index("--model-cfg") + 1])
        assert model_cfg["ckpt_dir"] == str(condition.policy.checkpoint_dir) and model_cfg["device"] == "cuda"
        assert argv[argv.index("--port") + 1] == str(serving.DEFAULT_PORT)
        if pool == "host":  # this pod's directory of the pool; 127.0.0.1, nothing advertised
            assert command["manifest"] == str(tmp_path / "serving/multigpu/pod-a/pod-a-gpu0-0.json")
            assert "--advertise" not in argv and "0.0.0.0" not in argv
            assert "no shared OpenWAM service in pool" in serving.live_issues(
                compute.bound(condition.compute), scenario.expected_service(condition), "xpolicylab")[0]
        elif pool:
            assert command["manifest"] == str(tmp_path / "serving/infer/pod-a-gpu0-0.json")
            assert argv[argv.index("--host") + 1] == "0.0.0.0" and "--advertise" in argv
            second = serving.service_command(case.config_path, hostname="pod-a", instance=1, advertise="infer-1")
            assert second["manifest"].endswith("infer/pod-a-gpu0-1.json")
            assert second["control_port"] == serving.DEFAULT_PORT + serving.INSTANCE_STRIDE
            assert second["argv"][second["argv"].index("--advertise") + 1] == "infer-1"
            assert "no shared OpenWAM service in pool infer" in serving.live_issues(
                condition.compute, scenario.expected_service(condition), "xpolicylab")[0]
        else:
            assert command["manifest"] == str(tmp_path / "serving/pod-a/gpu0.json")
            assert "does not exist" in serving.live_issues(condition.compute, scenario.expected_service(condition),
                                                           "xpolicylab")[0]  # no service yet: preflight refuses
        identity = {"gpu": {"name": "fixture", "driver_version": "fixture"},
                    "xpolicylab_view": scenario.expected_service(condition)}
        shared = SharedServer(XPolicyLabFlavor(_Model(object())), 2, Ledger(None), identity=identity)
        here = socket.gethostname()
        manifest = {None: None, "infer": tmp_path / "serving/infer/infer-pod-gpu0-0.json",
                    "host": tmp_path / f"serving/multigpu/{here}/{here}-gpu0-0.json"}[pool]
        finish = run(shared, tmp_path / "serving", host=here, manifest=manifest)
        if pool == "host":  # another pod running the same lock: its services are never asked
            other = tmp_path / "serving/multigpu/other-pod/other-pod-gpu0-0.json"
            other.parent.mkdir(parents=True)
            other.write_text(manifest.read_text())
        try:
            result = run_campaign(RoboDojoConfig.load(case.config_path), tmp_path / "campaign")
        finally:
            finish()
        assert len(result["attempts"]) == 6
        for row in result["attempts"]:
            assert row["status"] == "completed", row
            assert row["serving"]["session"].startswith(row["attempt_id"] + ".r") and row["serving"]["generates"] == 0
            events = (tmp_path / "campaign/attempts" / row["attempt_id"] / "events.jsonl").read_text().splitlines()
            started = [e for e in map(json.loads, events) if e.get("kind") == "run_started"]
            assert started and "oeh_eval.robodojo_launch" in started[-1]["payload"]["argv"]
            argv = started[-1]["payload"]["argv"]
            gpu = "1" if pool == "host" else "0"
            assert argv[argv.index("--env-gpu") + 1] == gpu and argv[argv.index("--policy-gpu") + 1] == gpu
            session = json.loads((tmp_path / "campaign/attempts" / row["attempt_id"] / "openwam-session.json").read_text())
            assert session["manifest"] == str(manifest or tmp_path / f"serving/{here}/gpu0.json")
            assert session["tried"] == []
        assert result["matched_comparisons"]["0"]["parity_1_2"]["status"] == "matched"
        assert not shared.sessions
    finally:
        case.temp.cleanup()
