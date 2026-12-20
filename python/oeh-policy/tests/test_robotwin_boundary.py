"""Source-backed RoboTwin/OpenWAM boundary tests; no benchmark result here.

The released OpenWAM RoboTwin client is the vendored upstream copy in
python/oeh-eval/tests/fixtures/robotwin (or OEH_TEST_OPENWAM_ROOT); the end-to-end campaign
runs of both conditions are in python/oeh-eval/tests/test_robotwin.py.
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy import robotwin_runner
from oeh_policy.contracts import observation_digest
from oeh_policy.robotwin import OpenWAMBackend, RoboTwinContract, import_official_client
from oeh_policy.runtime import Runtime
from oeh_policy.robotwin_entry import RoboTwinEndpoint, eval as oeh_eval_callback
from oeh_policy.evidence import validate_attempt

EVAL_TESTS = Path(__file__).resolve().parents[2] / "oeh-eval/tests"
KERNEL = os.environ.get("OEH_TEST_KERNEL", str(Path(__file__).resolve().parents[3] / "target/debug/oeh"))


@pytest.fixture(scope="session")
def openwam_source(tmp_path_factory):
    configured = os.environ.get("OEH_TEST_OPENWAM_ROOT")
    if configured:
        return Path(configured)
    vendored = EVAL_TESTS / "fixtures/robotwin/OpenWAM"
    if not vendored.is_dir():
        pytest.skip("released OpenWAM RoboTwin client source unavailable")
    target = tmp_path_factory.mktemp("openwam") / "OpenWAM"
    shutil.copytree(vendored, target)
    return target


@pytest.fixture
def official(openwam_source):
    if str(openwam_source) not in sys.path:
        sys.path.insert(0, str(openwam_source))
    return import_official_client(openwam_source / "benchmarks/robotwin/openwam2robotwin_interface.py")


@pytest.fixture
def fixture_host(tmp_path):
    sys.path.insert(0, str(EVAL_TESTS))
    try:
        import robotwin_fixture
    finally:
        sys.path.remove(str(EVAL_TESTS))
    return robotwin_fixture, robotwin_fixture.build(tmp_path / "host")


def _native():
    rgb = np.zeros((4, 5, 3), np.uint8)
    return {"observation": {"head_camera": {"rgb": rgb, "depth": "evaluator-only"},
                            "left_camera": {"rgb": rgb + 1},
                            "right_camera": {"rgb": rgb + 2},
                            "front_camera": {"rgb": rgb + 3}},
            "endpose": {"left_endpose": [0, 0, 0, 1, 0, 0, 0], "left_gripper": 1.,
                        "right_endpose": [0, 0, 0, 1, 0, 0, 0], "right_gripper": 1.},
            "pointcloud": {"oracle_object_pose": [1, 2, 3]}, "reward": 1.,
            "success": True, "layout_id": "oracle"}


def _action():
    # Two identity rot6d poses; no task or policy quality claim.
    return [0, 0, 0, 1, 0, 0, 0, 1, 0, 1,
            0, 0, 0, 1, 0, 0, 0, 1, 0, 1]


class _Env:
    """What robotwin_entry.eval reads from a RoboTwin task env, with RoboTwin's take_action bookkeeping."""
    task_name = "adjust_bottle"
    _oeh_last_setup_seed = 100001
    take_action_cnt = 0
    step_lim = 400
    eval_success = False

    def __init__(self):
        self.get_obs_calls = 0
        self.robot = SimpleNamespace(get_left_gripper_val=lambda: 1.0, get_right_gripper_val=lambda: 1.0)
        self.scene = SimpleNamespace(get_all_actors=lambda: [])

    def get_instruction(self):
        return "move object"

    def get_obs(self):
        self.get_obs_calls += 1
        return _native()

    def get_arm_pose(self, arm):
        return [0, 0, 0, 1, 0, 0, 0]

    def take_action(self, action, action_type):
        assert action_type == "ee"
        self.submitted = np.asarray(action).copy()
        self.take_action_cnt += 1
        self.eval_success = True


def test_policy_projection_copies_only_released_fields():
    source = _native()
    projected = RoboTwinContract().project_observation({"native": source, "instruction": "move object",
                                                         "evaluator_secret": "hide"})
    assert set(projected) == {"vision", "state", "instruction"}
    assert set(projected["vision"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
    assert set(projected["state"]) == {"left_endpose", "right_endpose", "left_gripper", "right_gripper"}
    source["observation"]["head_camera"]["rgb"][0, 0, 0] = 255
    assert projected["vision"]["cam_head"]["color"][0, 0, 0] == 0
    with pytest.raises(ValueError):
        RoboTwinContract().project_observation({"native": source, "instruction": " "})


def test_evaluator_record_is_the_policy_input():
    """The campaign's recorded observation and the OEH runtime's policy_input hash the same thing."""
    evidence = pytest.importorskip("oeh_eval.robotwin_evidence")
    for native in (_native(), {**_native(), "observation": {"head_camera": {"rgb": np.ones((3, 2, 3), np.uint8)}}}):
        policy = RoboTwinContract().project_observation({"native": native, "instruction": "move object"})
        recorded = evidence.project(native, np.str_("move object"))
        assert evidence.policy_input_digest(recorded) == observation_digest(policy)
        assert sorted(recorded) == list(evidence.FIELDS)


def test_exact_released_client_wire_boundary_and_native_conversion(official, monkeypatch):
    calls = []

    class FakeWire:
        def __init__(self, *args, **kwargs):
            pass
        def ping(self):
            return {"type": official.transport.PONG}
        def reset(self):
            return {"type": official.transport.RESET_ACK}
        def predict(self, payload):
            calls.append(payload)
            return {"action": _action()}
        def close(self):
            pass

    monkeypatch.setattr(official, "WSPolicyClient", FakeWire)
    direct_client = official.ModelClient(action_type="ee", state_dim=20)
    fast_client = official.ModelClient(action_type="ee", state_dim=20)
    native = _native()

    class Env:
        step_lim = 400
        take_action_cnt = 0
        task_name = "adjust_bottle"
        def get_instruction(self):
            return "move object"
        def take_action(self, action, action_type):
            self.action = np.asarray(action).copy()
            self.action_type = action_type

    env = Env()
    official.eval(env, direct_client, native)
    projected = RoboTwinContract().project_observation({"native": native, "instruction": "move object"})
    backend = OpenWAMBackend(fast_client, official)
    backend.update_obs(projected)
    fast_native = backend.get_action()[0]
    np.testing.assert_array_equal(fast_native, env.action)
    assert env.action_type == "ee" and fast_native.shape == (16,)
    assert calls[0] == calls[1]
    assert set(calls[1]) == {"images", "prompt", "state"}
    assert set(calls[1]["images"]) == {"head_camera", "left_wrist_camera", "right_wrist_camera"}
    assert len(calls[1]["state"]) == 20
    assert "oracle" not in str(calls[1]) and "layout_id" not in str(calls[1])


def test_real_websocket_policy_boundary_excludes_evaluator_fields(official):
    try:
        from websockets.sync.server import serve
    except ImportError:
        pytest.skip("websockets.sync server unavailable")
    received = []

    def handler(socket):
        for raw in socket:
            message = json.loads(raw)
            received.append(message)
            if message["type"] == "ping":
                socket.send(json.dumps({"type": "pong"}))
            elif message["type"] == "reset":
                socket.send(json.dumps({"type": "reset_ack"}))
            elif message["type"] == "obs":
                socket.send(json.dumps({"type": "action", "action": _action()}))
            else:
                raise AssertionError(message)

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        client = official.ModelClient(port=port, action_type="ee", state_dim=20)
        backend = OpenWAMBackend(client, official)
        backend.reset()
        backend.update_obs(RoboTwinContract().project_observation(
            {"native": _native(), "instruction": "move object", "evaluator_secret": "hide"}))
        assert backend.get_action()[0].shape == (16,)
        client._client.close()
        server.shutdown()
        thread.join(timeout=3)
    observed = [message for message in received if message["type"] == "obs"]
    assert len(observed) == 1
    assert set(observed[0]) == {"type", "images", "prompt", "state"}
    assert "oracle" not in str(observed[0]) and "layout_id" not in str(observed[0])


def test_pure_slow_is_not_a_robotwin_condition():
    with pytest.raises(ValueError, match="fast, hybrid and review conditions only"):
        RoboTwinContract().validate_config({"schema": "oeh.policy.v1", "benchmark": "robotwin",
                                             "embodiment": "dual_arm_ee16",
                                             "mode": "slow", "kernel": "k", "repository": "r",
                                             "output": "o", "model_id": "m", "checkpoint_sha256": "0" * 64,
                                             "normalization_sha256": "0" * 64, "identity_files": {},
                                             "max_chunk_steps": 1, "native_step_limit": 1, "wall_seconds": 1,
                                             "decision_seconds": 1, "action_limits": {}, "robotwin": {}})


def test_pinned_native_seed_and_aggregate_denominator_contract(official):
    source = Path(os.environ.get("OEH_TEST_ROBOTWIN_ROOT", "/private/tmp/oeh-robotwin-source"))
    script = source / "script/eval_policy.py"
    if not script.exists():
        pytest.skip("pinned official RoboTwin source unavailable")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    assert revision == "0aeea2d669c0f8516f4d5785f0aa33ba812c14b4"
    text = script.read_text()
    assert "st_seed = 100000 * (1 + seed)" in text
    assert "TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)" in text
    assert "TASK_ENV.plan_success and TASK_ENV.check_success()" in text
    assert 'file.write("\\n".join(map(str, np.array(suc_nums) / test_num)))' in text
    assert "test_num = 100" in text  # one-episode wrapper cap does not change main's denominator
    robot = (source / "envs/robot/robot.py").read_text()
    conversion = (Path(official.__file__).parents[1] / "utils/action_conversion.py").read_text()
    assert "t3d.quaternions.mat2quat(endpose_arr[:3, :3])" in robot
    assert "RoboTwin endpose quaternions are xyzw" in conversion
    base = (source / "envs/_base_task.py").read_text()
    assert "np.random.rand()" in base.split("def _update_render", 1)[1].split("def get_obs", 1)[0]


def test_freeze_pins_native_and_client_files_with_synthetic_weights(fixture_host, tmp_path):
    fx, host = fixture_host
    if not Path(KERNEL).is_file():
        pytest.skip("built OEH kernel unavailable (OEH_TEST_KERNEL)")
    frozen = json.loads(fx.oeh_config(host, tmp_path / "fast.frozen.json", kernel=KERNEL).read_text())
    native = frozen["robotwin"]
    assert frozen["benchmark"] == "robotwin" and frozen["data_kind"] == "synthetic"
    assert native["source_commit"] == host.commit
    assert native["tracked_diff_sha256"] == __import__("hashlib").sha256(b"").hexdigest()
    assert str(host.client_dir / "eval_policy_wrapper.py") in frozen["identity_files"]
    assert "port" not in native and "host" not in native
    # Only a synthetic-labelled fixture may name a RoboTwin commit other than the pin.
    with pytest.raises(ValueError, match="RoboTwin source must be 0aeea2d"):
        RoboTwinContract().validate_config({**frozen, "data_kind": "simulation"})
    contract = RoboTwinContract()
    contract.validate_config(frozen)
    assert contract.accepted is not None
    (host.checkpoint / "normalization_stats.npy").write_bytes(b"changed")
    contract.validate_config(frozen)  # this instance already hashed these files in this process
    with pytest.raises(ValueError, match="identity mismatch"):
        RoboTwinContract().validate_config(frozen)


def test_real_kernel_sim_readiness_admission_and_receipt(tmp_path):
    if not Path(KERNEL).is_file():
        pytest.skip("built OEH kernel unavailable (OEH_TEST_KERNEL)")
    class FixtureContract(RoboTwinContract):
        def validate_config(self, value):
            return copy.deepcopy(value)
    class FixtureBackend:
        def reset(self):
            self.connected = True
        def update_obs(self, obs):
            self.obs = obs
        def get_action(self):
            return [np.asarray([0, 0, 0, 0, 0, 0, 1, 1,
                                0, 0, 0, 0, 0, 0, 1, 1], np.float32)]
    cfg = {"schema": "oeh.policy.v1", "benchmark": "robotwin", "mode": "fast",
           "kernel": KERNEL, "repository": str(Path(__file__).resolve().parents[3]),
           "output": str(tmp_path / "attempt"), "model_id": "synthetic-openwam-fixture",
           "checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64,
           "identity_files": {}, "max_chunk_steps": 1, "native_step_limit": 2,
           "wall_seconds": 30, "decision_seconds": 10,
           "action_limits": {"native_action": "ee16", "finite": True},
           "data_kind": "synthetic"}
    runtime = Runtime(cfg, FixtureBackend(), contract=FixtureContract())

    async def episode():
        await runtime.start()
        await runtime.update_obs({"native": _native(), "instruction": "move object"})
        rows = await runtime.get_action()
        ticket = await runtime.before_action(rows[0])
        await runtime.after_action(ticket, rows[0], _native()["endpose"], True)
        await runtime.close("synthetic_native_terminal")
        return ticket

    ticket = asyncio.run(episode())
    assert ticket["step"] == 0
    assert any(row["kind"] == "oeh_receipt" for row in runtime.events)
    assert any(row["kind"] == "native_action_authorized" for row in runtime.events)
    assert any(row["kind"] == "policy_input" for row in runtime.events)


def test_callback_requires_the_evaluator_reset_hook():
    with pytest.raises(RuntimeError, match="native reset hook"):
        oeh_eval_callback(SimpleNamespace(take_action_cnt=0), SimpleNamespace(), _native())


def test_callback_submits_one_ticketed_native_action_without_re_rendering():
    class Model:
        contract = RoboTwinContract()
        backend = SimpleNamespace(official=SimpleNamespace(_apply_step_lim_override=lambda env: None))
        cfg = {"action_limits": {"native_action": "ee16", "finite": True}}
        native_calls = 0
        loop = SimpleNamespace(is_closed=lambda: False)
        def __init__(self):
            self.rows = []
        def append(self, kind, payload):
            self.rows.append(kind)
        def update_obs(self, value):
            assert set(value) == {"native", "instruction"}
            self.rows.append("policy_update")
        def get_action(self):
            return [np.asarray([0, 0, 0, 0, 0, 0, 1, 1,
                                0, 0, 0, 0, 0, 0, 1, 1], np.float32)]
        def before_action(self, action):
            self.rows.append("authorized")
            return {"trace_id": "ticket-1", "action_sha256": "abc"}
        def after_action(self, evidence):
            np.testing.assert_array_equal(evidence["action"], env.submitted)
            assert evidence["terminal"] is True
            assert set(evidence["state"]) == {"left_endpose", "left_gripper", "right_endpose", "right_gripper"}
            self.rows.append("receipt")
        def finish(self, reason):
            self.rows.append(reason)
    env, model = _Env(), Model()
    oeh_eval_callback(env, model, _native())
    assert env.take_action_cnt == 1
    # get_obs() re-renders and, under RoboTwin's random lighting, draws from np.random: never call it here.
    assert env.get_obs_calls == 0
    assert model.rows == ["native_reset", "policy_update", "authorized", "native_action_submitted", "receipt",
                          "native_terminal_observed", "native_terminal"]


def test_runner_refuses_a_configuration_the_policy_rejects(tmp_path, monkeypatch):
    evaluation = pytest.importorskip("oeh_eval.runtime_config")
    config = tmp_path / "hybrid.frozen.json"
    config.write_text(json.dumps({"schema": "oeh.policy.v1", "benchmark": "robotwin", "mode": "hybrid"}))
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "policy-events.jsonl"))
    monkeypatch.setenv("OEH_POLICY_CONFIG", str(config))
    monkeypatch.setenv(evaluation.EXPECTED_ENV, json.dumps({"step_lim": 900}))
    with pytest.raises(SystemExit) as stopped:
        robotwin_runner.main()
    assert stopped.value.code == 2
    report = json.loads((tmp_path / evaluation.ENV_FILE).read_text())
    assert report["refused"].startswith("OEH policy configuration rejected")
    assert not (tmp_path / "policy-events.jsonl").exists()


def test_complete_endpoint_real_wire_kernel_and_native_boundary(official, tmp_path, monkeypatch):
    evidence = pytest.importorskip("oeh_eval.robotwin_evidence")
    campaign = pytest.importorskip("oeh_eval.campaign")
    try:
        from websockets.sync.server import serve
    except ImportError:
        pytest.skip("websockets.sync server unavailable")
    if not Path(KERNEL).is_file():
        pytest.skip("built OEH kernel unavailable (OEH_TEST_KERNEL)")
    repository = Path(__file__).resolve().parents[3]
    client_path = Path(official.__file__).resolve()
    source = client_path.parents[2]
    monkeypatch.setattr(RoboTwinContract, "validate_config", lambda self, cfg: copy.deepcopy(cfg))

    def handler(socket):
        for raw in socket:
            message = json.loads(raw)
            if message["type"] == "ping":
                socket.send(json.dumps({"type": "pong"}))
            elif message["type"] == "reset":
                socket.send(json.dumps({"type": "reset_ack"}))
            elif message["type"] == "obs":
                assert set(message) == {"type", "images", "prompt", "state"}
                socket.send(json.dumps({"type": "action", "action": _action()}))

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        cfg = {"schema": "oeh.policy.v1", "benchmark": "robotwin", "mode": "fast",
               "kernel": KERNEL, "repository": str(repository),
               "output": str(tmp_path / "runtime"), "model_id": "synthetic-openwam-fixture",
               "checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64,
               "identity_files": {str(client_path): "fixture"},
               "max_chunk_steps": 1, "native_step_limit": 400, "wall_seconds": 30,
               "decision_seconds": 10, "action_limits": {"native_action": "ee16", "finite": True},
               "data_kind": "synthetic",
               "robotwin": {"openwam_root": str(source), "official_client_path": str(client_path),
                             "action_type": "ee", "send_state": True, "state_dim": 20,
                             "task_name": "adjust_bottle", "task_config": "demo_clean", "seed": 0,
                             "instruction_type": "unseen"}}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(cfg))
        sidecar = tmp_path / "events.jsonl"
        monkeypatch.setenv("OEH_POLICY_CONFIG", str(config_path))
        monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
        monkeypatch.setenv("ROBOTWIN_RUN_ID", "synthetic-one")
        usr_args = {"host": "127.0.0.1", "port": port, "action_type": "ee", "send_state": True, "state_dim": 20,
                    "task_name": "adjust_bottle", "task_config": "demo_clean", "seed": 0, "instruction_type": "unseen"}
        with pytest.raises(RuntimeError, match="runner owns the attempt sidecar"):
            RoboTwinEndpoint(usr_args)
        log = evidence.EvidenceLog(sidecar)  # what oeh_eval.robotwin_client creates before any policy code
        model = RoboTwinEndpoint(usr_args)
        env = _Env()
        env.task_name = "adjust_bottle"
        try:
            model.reset()
            native = env.get_obs()
            projected = evidence.project(native, env.get_instruction())
            _, bound = log.observation(projected, native_step=0, bind_policy_input=True)
            log.initial_layout(env, actual_seed=env._oeh_last_setup_seed, policy_input_sha256=bound)
            oeh_eval_callback(env, model, native)
        finally:
            if not model.loop.is_closed():
                model.finish("test_cleanup")
            server.shutdown()
            thread.join(timeout=3)
    assert env.take_action_cnt == 1
    evidence_dir = tmp_path / "runtime/synthetic-one/fast"
    verdict = validate_attempt(evidence_dir, sidecar)
    assert verdict["integrity_ok"], verdict
    rows = [json.loads(line) for line in sidecar.read_text().splitlines()]
    assert sum(row["kind"] == "native_action_submitted" for row in rows) == 1
    imported = []
    recorder = SimpleNamespace(
        path=sidecar.parent,
        manifest={"scenario": {"permitted_observations": ["instruction", "state", "vision"]},
                  "condition": {"model": {}}},
        append=lambda kind, payload: imported.append((kind, payload)),
        attach=lambda name, path: None,
    )
    summary = campaign._import_sidecar(recorder, sidecar)
    assert summary["initial_observation_sha256"] == next(
        row["payload"]["sha256"] for row in rows if row["kind"] == "observation")
    assert summary["proposed_actions"] == summary["executed_actions"] == 1
    assert summary["oeh_admissions"] == summary["oeh_receipts"] == 1
    assert not any(kind in {"native_outcome", "judge_result"} for kind, _ in imported)
    corrupted = copy.deepcopy(rows)
    next(row["payload"] for row in corrupted if row["kind"] == "observation")["policy_input_sha256"] = "0" * 64
    corrupted_path = tmp_path / "corrupted-policy-input.jsonl"
    corrupted_path.write_text("\n".join(json.dumps(row) for row in corrupted) + "\n")
    # A mismatch across rows is an evidence issue of the attempt (it cannot seal completed), not a rejected sidecar:
    # its rows stay in the record (review 2026-09-28).
    assert "recorded observation differs from policy input" in \
        campaign._import_sidecar(recorder, corrupted_path)["consistency_issues"]
    assert any(row["kind"] == "initial_layout_incomplete" for row in rows)  # the fixture scene has no actors
    assert any(row["kind"] == "native_terminal_observed" for row in rows)
    assert not any(row["kind"] == "native_outcome" for row in rows)
