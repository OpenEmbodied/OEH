"""Synthetic model/env tests against the pinned released LIBERO client/server code."""
import base64
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from oeh_policy.contracts import digest, file_digest
from oeh_policy.libero_boundary import (BENCHMARKS, OfficialModelBoundary, load_official_conversion,
                                         project_wire_observation)
from oeh_policy.libero_client import NativeEnvGateway, NativePolicyClient, ReceiptTransport
from oeh_policy.libero_config import (check as check_frozen, check_client, freeze as freeze_libero,
                                      resolve_config_path)
from oeh_policy.libero_runtime import LiberoBackend, LiberoContract
from oeh_policy.libero_server import LiberoService
from oeh_policy.evidence import validate_attempt


# XPolicyLab fa431ec's OpenWAM checkout: OEH_TEST_OPENWAM_ROOT (OPENWAM_SOURCE_ROOT is the older name). No default
# path: one developer's own path made these tests run on one machine and skip on every other (first CI, 2026-09-29).
SOURCE = Path(os.environ.get("OEH_TEST_OPENWAM_ROOT") or os.environ.get("OPENWAM_SOURCE_ROOT") or "/nonexistent")


def _image():
    # The projector leaves the official client's already encoded PNG unchanged.
    return base64.b64encode(b"synthetic-png-fixture").decode()


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
def test_policy_server_real_predict_boundary_excludes_evaluator_only(benchmark, monkeypatch):
    if not (SOURCE / "openwam/deploy/server.py").is_file():
        pytest.skip("pinned OpenWAM source not available (set OEH_TEST_OPENWAM_ROOT)")
    monkeypatch.syspath_prepend(str(SOURCE))
    # Import the actual server and preprocessing source without its heavyweight
    # package __init__ (which imports torch before the synthetic model exists).
    for name in ("openwam", "openwam.deploy"):
        package = ModuleType(name)
        package.__path__ = [str(SOURCE / name.replace(".", "/"))]
        monkeypatch.setitem(sys.modules, name, package)
    prep_name = "openwam.deploy.obs_preprocess"
    prep_spec = importlib.util.spec_from_file_location(prep_name, SOURCE / "openwam/deploy/obs_preprocess.py")
    prep = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep)
    monkeypatch.setitem(sys.modules, prep_name, prep)
    spec = importlib.util.spec_from_file_location("oeh_real_openwam_server", SOURCE / "openwam/deploy/server.py")
    server_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server_module)
    observed = []

    class Preprocessor:
        def preprocess(self, payload):
            observed.append(("preprocessor", set(payload), set(payload["images"])))
            return {"image": "synthetic-frame", "prompt": payload["prompt"],
                    "state": payload["state"]}

    class Model:
        def predict_action(self, payload):
            observed.append(("model", set(payload), payload["prompt"]))
            return np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1], dtype=np.float32)

    official = server_module.PolicyServer(engine=object(), cfg={})
    official._policy = Model()
    official._obs_preprocessor = Preprocessor()
    boundary = OfficialModelBoundary(official)
    raw = {"type": "obs", "images": {"head_camera": _image(),
           "left_wrist_camera": None, "right_wrist_camera": None,
           "oracle_object_pose": [1, 2, 3]}, "prompt": "put bowl on plate",
           "state": [0.0] * 10, "native_success": True, "reward": 1.0,
           "layout_id": "hidden", "evaluator": {"future": "secret"}}
    response = boundary.predict(raw)
    assert response["type"] == "action" and len(response["action"]) == 10
    assert observed[0] == ("preprocessor", {"type", "images", "prompt", "state"},
                           {"head_camera", "left_wrist_camera", "right_wrist_camera"})
    assert observed[1] == ("model", {"image", "prompt", "state"}, "put bowl on plate")
    assert "native_success" not in boundary.last_model_input
    assert "oracle_object_pose" not in boundary.last_model_input["images"]
    assert project_wire_observation(raw) == boundary.last_model_input


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
def test_official_client_native_step_joins_ticket_and_receipt(benchmark, monkeypatch):
    client_path = SOURCE / "benchmarks" / BENCHMARKS[benchmark] / "openwam2libero_interface.py"
    if not client_path.is_file():
        pytest.skip("pinned OpenWAM client not available (set OEH_TEST_OPENWAM_ROOT)")
    monkeypatch.syspath_prepend(str(SOURCE))
    convert = load_official_conversion(SOURCE, benchmark, file_digest(client_path))
    raw = np.array([.1, -.2, .3, 1, 0, 0, 0, 1, 0, -1], dtype=np.float32)
    expected = convert(raw)

    class Transport:
        def __init__(self):
            self.payloads = []
            self.receipts = []
        def ping(self):
            return {"type": "pong", "representation": "eef"}
        def reset(self):
            return {"type": "reset_ack"}
        def predict(self, payload):
            self.payloads.append(payload)
            return {"type": "action", "action": raw.tolist(), "oeh_ticket": {
                "id": "synthetic-admission", "action_sha256": digest(expected.tolist())}}
        def receipt(self, ticket, action, terminal, state, state_sha256):
            self.receipts.append((ticket, np.asarray(action).tolist(), terminal, state_sha256))
            return {"type": "oeh_receipt_ack"}
        def close(self):
            pass

    transport = Transport()
    from benchmarks.utils import libero_obs_to_eef10
    bridge = NativePolicyClient(transport, convert, libero_obs_to_eef10)
    # Exercise the released benchmark client itself, not a copied payload or
    # conversion implementation. The source file's digest is pinned above.
    spec = importlib.util.spec_from_file_location("official_libero_client_fixture", client_path)
    official_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official_module)
    policy = official_module.OpenWAMLiberoPolicy(_client=bridge)

    class Env:
        def __init__(self):
            self.steps = 0
        def step(self, action):
            self.steps += 1
            return ({"robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1]),
                     "robot0_gripper_qpos": np.zeros(2)}, 0.0, True, {"native_only": 7})

    env = NativeEnvGateway(Env(), bridge)
    # Official 30-step settle actions run before policy.reset, therefore bypass
    # authorization; they are frozen native pre-rollout steps, not model actions.
    env.step(np.zeros(7, dtype=np.float32))
    policy.reset()
    obs = {"agentview_image": np.zeros((256, 256, 3), dtype=np.uint8),
           "robot0_eye_in_hand_image": np.zeros((256, 256, 3), dtype=np.uint8),
           "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1]),
           "robot0_gripper_qpos": np.zeros(2), "oracle_success": True}
    action = policy.act(obs, "put bowl on plate")
    assert np.array_equal(action, expected)
    assert "oracle_success" not in transport.payloads[0]
    assert set(transport.payloads[0]) == {"images", "prompt", "state"}
    assert len(transport.payloads[0]["state"]) == 10
    with pytest.raises(ValueError, match="differs"):
        env.step(np.zeros(7, dtype=np.float32))
    assert env.env.steps == 1  # rejection happened before native submission
    env.step(action)
    assert env.env.steps == 2
    assert len(transport.receipts) == 1 and transport.receipts[0][2] is True
    assert bridge.pending is None and bridge.active is False
    assert bridge.native_submissions[0]["status"] == "acknowledged"


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
def test_released_one_task_loop_keeps_native_judge_and_receipts(benchmark, monkeypatch, tmp_path):
    folder = BENCHMARKS[benchmark]
    if not (SOURCE / "benchmarks" / folder / "single_eval.py").is_file():
        pytest.skip("pinned OpenWAM evaluator not available (set OEH_TEST_OPENWAM_ROOT)")
    run_official = pytest.importorskip("oeh_eval.libero_official").run
    root = tmp_path / "LIBERO"
    (root / "libero/libero/assets").mkdir(parents=True)
    monkeypatch.setenv("LIBERO_PATH", str(root))
    monkeypatch.setenv("LIBERO_CONFIG_ROOT", str(tmp_path / "libero-config"))
    monkeypatch.setenv("LIBERO_PLUS_PATH", str(root))
    monkeypatch.setenv("LIBERO_PLUS_CONFIG_ROOT", str(tmp_path / "libero-plus-config"))
    monkeypatch.delenv("OEH_EVAL_EVENTS", raising=False)

    class Task:
        problem_folder = "synthetic"
        bddl_file = "test.bddl"
        name = "synthetic_task"
        language = "put bowl on plate"

    class Suite:
        def get_task(self, index):
            assert index == 0
            return Task()
        def get_task_init_states(self, index):
            return []

    def obs():
        return {"agentview_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((256, 256, 3), dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1]),
                "robot0_gripper_qpos": np.zeros(2), "oracle_success": True}

    environments = []
    class Env:
        def __init__(self, **kwargs):
            self.steps = 0
            environments.append(self)
        def seed(self, value):
            self.seed_value = value
        def reset(self):
            return obs()
        def step(self, action):
            self.steps += 1
            return obs(), 0.0, self.steps == 31, {"native_judge": True}
        def close(self):
            pass

    import types
    root_module = types.ModuleType("libero")
    nested = types.ModuleType("libero.libero")
    bench = types.ModuleType("libero.libero.benchmark")
    envs = types.ModuleType("libero.libero.envs")
    nested.get_libero_path = lambda key: str(root / "libero/libero" / key)
    nested.benchmark = bench
    bench.get_benchmark_dict = lambda: {"libero_spatial": Suite}
    envs.OffScreenRenderEnv = Env
    root_module.libero = nested
    for name, module in (("libero", root_module), ("libero.libero", nested),
                         ("libero.libero.benchmark", bench), ("libero.libero.envs", envs)):
        monkeypatch.setitem(sys.modules, name, module)
    if benchmark == "libero_plus":
        torch = types.ModuleType("torch")
        torch.manual_seed = lambda value: None
        torch.cuda = types.SimpleNamespace(manual_seed_all=lambda value: None)
        torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False))
        monkeypatch.setitem(sys.modules, "torch", torch)

    client_path = SOURCE / "benchmarks" / folder / "openwam2libero_interface.py"
    convert = load_official_conversion(SOURCE, benchmark, file_digest(client_path))
    raw = np.array([.1, -.2, .3, 1, 0, 0, 0, 1, 0, -1], dtype=np.float32)
    expected = convert(raw)
    transports = []
    class Transport:
        def __init__(self):
            self.payloads = []
            self.receipts = []
            transports.append(self)
        def ping(self):
            return {"type": "pong", "representation": "eef"}
        def reset(self):
            return {"type": "reset_ack"}
        def predict(self, payload):
            self.payloads.append(payload)
            return {"type": "action", "action": raw.tolist(), "oeh_ticket": {
                "id": "synthetic-ticket", "action_sha256": digest(expected.tolist())}}
        def receipt(self, ticket, action, terminal, state, state_sha256):
            self.receipts.append((ticket, action, terminal, state_sha256))
            return {"type": "oeh_receipt_ack"}
        def close(self):
            pass

    native = {}

    def wrap_env(env):
        native["env"] = NativeEnvGateway(env, None)
        return native["env"]

    def make_client(kwargs, interface):
        native["client"] = native["env"].client = NativePolicyClient(
            Transport(), interface.native_eef10_to_libero7d, interface.libero_obs_to_eef10)
        return native["client"]

    argv = ["--config", str(SOURCE / "benchmarks" / folder / "policy_config.yml"), "--suite", "libero_spatial",
            "--task-id", "0", "--trial-start", "0", "--num-trials", "1",
            "--result-dir", str(tmp_path / "results")]
    code = run_official(SOURCE, benchmark, argv, make_client=make_client, wrap_env=wrap_env)
    result = __import__("json").loads((tmp_path / "results/results.json").read_text())
    assert code == 0 and result["trials"][0]["success"] is True
    assert result["trials"][0]["policy_steps"] == 1
    assert environments[0].steps == 31  # 30 official settles + one judged step
    assert len(transports[0].receipts) == 1
    assert len(native["client"].native_submissions) == 1
    assert "oracle_success" not in transports[0].payloads[0]


def _synthetic_frozen(tmp_path, benchmark, mode, kernel_binary=None, providers=None, libero_python=None,
                      escalation=None, review=None):
    import json
    import subprocess
    source = tmp_path / "source"
    benchmark_root = tmp_path / "benchmark"
    folder = f"benchmarks/{BENCHMARKS[benchmark]}"
    files = [f"{folder}/single_eval.py", f"{folder}/openwam2libero_interface.py",
             f"{folder}/policy_config.yml", "benchmarks/utils/client.py",
             "benchmarks/utils/transport.py", "benchmarks/utils/action_conversion.py",
             "openwam/deploy/server.py", "openwam/deploy/obs_preprocess.py",
             "openwam/deploy/policy.py"]
    for name in files:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"synthetic fixture: {name}\n")
    benchmark_root.mkdir()
    (benchmark_root / "task.txt").write_text("synthetic benchmark\n")
    for root in (source, benchmark_root):
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture",
                        "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True)
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    (ckpt / "checkpoint_step_10690.safetensors").write_bytes(b"synthetic checkpoint")
    (ckpt / "normalization_stats.npy").write_bytes(b"synthetic stats")
    (ckpt / "config.yaml").write_text("synthetic training config\n")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("synthetic deploy config\n")
    kernel = kernel_binary or tmp_path / "oeh"
    if kernel_binary is None:
        kernel.write_bytes(b"synthetic kernel")
    provider = providers
    if provider is None:
        provider = tmp_path / "providers.yaml"
        provider.write_text("providers:\n  codex: {api_mode: codex_exec, env: OEH_CODEX_HOME, program: codex,"
                            " reasoning_effort: high}\n")
    template = json.loads((Path(__file__).resolve().parents[1] / "examples" /
                           f"{BENCHMARKS[benchmark]}-{mode}.template.json").read_text())
    template.update(source_root=str(source), benchmark_root=str(benchmark_root),
                    checkpoint_dir=str(ckpt), official_deploy_config=str(deploy),
                    official_client_config=str(source / folder / "policy_config.yml"),
                    kernel=str(kernel), output=str(tmp_path / "attempt"),
                    compute={"device": "cpu", "gpu": "synthetic", "server_env": "synthetic"})
    if mode == "hybrid":
        template["brain"]["providers_path"] = str(provider)
        template["osc_controller"] = {"python": str(libero_python)}
        template["escalation"].update(escalation or {})
    if mode == "review":
        template["osc_controller"] = {"python": str(libero_python)}
        template["review"].update(review or {})
    frozen = freeze_libero(template)
    return frozen, source, ckpt


@pytest.mark.parametrize("benchmark", ["libero", "libero_plus"])
@pytest.mark.parametrize("mode", ["fast", "hybrid"])
def test_frozen_policy_identity_and_protocol(benchmark, mode, tmp_path, robosuite_python):
    frozen, source, ckpt = _synthetic_frozen(tmp_path, benchmark, mode, libero_python=robosuite_python)
    folder = f"benchmarks/{BENCHMARKS[benchmark]}"
    check_frozen(frozen)
    contract = LiberoContract(benchmark)
    assert contract.validate_config(frozen)["benchmark"] == benchmark
    assert frozen["embodiment"] == "single_arm_eef"
    projected = contract.project_observation({"images": {"head_camera": _image()},
        "prompt": "put bowl on plate", "state": [0] * 10, "oracle_success": True})
    assert set(projected) == {"type", "images", "prompt", "state", "instruction"}
    assert contract.ledger_payload(None, projected) is None
    assert contract.validate_action([0] * 7, frozen["action_limits"]) == [0] * 7
    if mode == "fast":
        assert contract.persona_path is None and "osc_controller" not in frozen
    else:
        assert contract.persona_path.name == "method_single_arm.txt"
        osc = frozen["osc_controller"]
        assert osc["output_max"] == [0.05, 0.05, 0.05, 0.5, 0.5, 0.5] and osc["robosuite_version"] == "1.4.0"
        assert {osc["path"], str(contract.persona_path), frozen["brain"]["providers_path"]} <= set(frozen["identity_files"])
        assert frozen["brain"]["provider_declaration"]["reasoning_effort"] == "high"
        assert frozen["escalation"]["control_hz"] == 20 and frozen["primitives"]["chunk_rows"] == 32
        for change in ({"escalation": {**frozen["escalation"], "control_hz": 25}},
                       {"embodiment": "dual_arm_ee16"}, {"primitives": {**frozen["primitives"], "chunk_rows": 64}}):
            with pytest.raises(ValueError):
                check_frozen({**frozen, **change})
        Path(osc["path"]).write_text(Path(osc["path"]).read_text().replace("0.05", "0.06"))
        with pytest.raises(ValueError, match="identities changed"):
            check_frozen(frozen)
        Path(osc["path"]).unlink()
        with pytest.raises(ValueError, match="missing"):
            check_frozen(frozen)
    assert frozen["checkpoint_sha256"] == file_digest(ckpt / "checkpoint_step_10690.safetensors")
    assert frozen["source_git"]["commit"] and frozen["benchmark_git"]["commit"]
    (source / folder / "single_eval.py").write_text("tampered\n")
    with pytest.raises(ValueError, match="identities changed|missing"):
        check_frozen(frozen)


def test_libero_backend_calls_actual_official_model_boundary_once():
    payloads = []
    class Official:
        def reset(self):
            payloads.clear()
        def predict(self, value):
            payloads.append(value)
            return {"action": [0, 0, 0, 1, 0, 0, 0, 1, 0, -1],
                    "latency_ms": 1.0, "step": 1}
    backend = LiberoBackend(Official(), lambda raw: np.zeros(7, dtype=np.float32))
    backend.reset()
    backend.update_obs({"type": "obs", "images": {"head_camera": _image()},
                        "prompt": "put bowl on plate", "state": [0] * 10,
                        "evaluator_only": {"success": True}})
    assert backend.get_action() == [[0] * 7]
    assert len(payloads) == 1 and "evaluator_only" not in payloads[0]
    assert set(payloads[0]) == {"type", "images", "prompt", "state"}


def test_ambiguous_native_step_keeps_unacknowledged_submission():
    expected = np.zeros(7, dtype=np.float32)
    class Transport:
        def reset(self):
            return {"type": "reset_ack"}
        def predict(self, payload):
            return {"action": [0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
                    "oeh_ticket": {"id": "synthetic", "action_sha256": digest(expected.tolist())}}
    bridge = NativePolicyClient(Transport(), lambda raw: expected,
                                lambda *args: np.zeros(10, dtype=np.float32))
    bridge.reset()
    bridge.predict({"images": {}, "prompt": "synthetic", "state": [0] * 10})
    class Env:
        def step(self, action):
            raise RuntimeError("synthetic ambiguous native failure")
    with pytest.raises(RuntimeError, match="ambiguous"):
        NativeEnvGateway(Env(), bridge).step(expected)
    assert bridge.native_submissions == [{"ticket": bridge.pending,
                                          "action": expected.tolist(),
                                          "status": "submitted_unacknowledged"}]


@pytest.mark.asyncio
# The LIBERO-Plus run of this real-kernel path is the slow set's: the same code with the other benchmark.
@pytest.mark.parametrize("benchmark", ["libero", pytest.param("libero_plus", marks=pytest.mark.slow)])
async def test_synthetic_libero_fast_endpoint_real_kernel_admission(benchmark, tmp_path, monkeypatch):
    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not kernel:
        pytest.skip("real kernel binary not supplied")
    frozen, _, _ = _synthetic_frozen(tmp_path, benchmark, "fast", Path(kernel))
    class Official:
        def __init__(self):
            self.inputs = []
        def _ckpt_contract(self):
            return {"representation": "eef"}
        def reset(self):
            self.inputs.clear()
        def predict(self, payload):
            self.inputs.append(payload)
            return {"action": [0, 0, 0, 1, 0, 0, 0, 1, 0, 1], "step": 1, "latency_ms": 1.0}
        def shutdown(self):
            pass
    monkeypatch.setattr("oeh_policy.libero_server.load_official_conversion",
                        lambda *args: lambda raw: np.zeros(7, dtype=np.float32))
    official = Official()
    service = LiberoService(frozen, official_server=official)
    try:
        assert service.ping()["representation"] == "eef"
        assert (await service.reset())["type"] == "reset_ack"
        response = await service.predict({"type": "obs", "images": {"head_camera": _image()},
            "prompt": "put bowl on plate", "state": [0] * 10,
            "oracle_success": True, "layout_id": "private"})
        assert response["type"] == "action"
        assert response["oeh_ticket"]["action_sha256"] == digest([0.0] * 7)
        assert len(official.inputs) == 1
        assert set(official.inputs[0]) == {"type", "images", "prompt", "state"}
        state = [0.0] * 10
        ack = await service.receipt({"type": "oeh_receipt", "ticket": response["oeh_ticket"],
            "action": [0.0] * 7, "terminal": True, "state": state,
            "state_sha256": digest(state)})
        assert ack["type"] == "oeh_receipt_ack"
    finally:
        await service.close("synthetic_test_end")
    report = validate_attempt(Path(frozen["output"]))
    assert report["integrity_ok"], report
    assert report["executed_steps"] == 1


class _Evidence:
    def __init__(self):
        self.rows = []
    def forward(self, rows, source):
        self.rows.extend((row["kind"], source) for row in rows)
    def append(self, kind, payload):
        self.rows.append((kind, "client"))


def test_receipt_transport_forwards_server_events_and_hides_them_from_the_official_client():
    class Official:
        def __init__(self):
            self.sent = []
        def ping(self):
            return {"type": "pong", "representation": "eef", "oeh_events": []}
        def reset(self):
            return {"type": "reset_ack", "oeh_events": [{"kind": "policy_identity", "payload": {}}]}
        def predict_once(self, payload):
            error = RuntimeError("[500] oeh_policy_error")
            error.raw_body = '{"type": "error", "oeh_events": [{"kind": "endpoint_failure", "payload": {}}]}'
            raise error
        def _roundtrip(self, message, reconnect=True):
            self.sent.append(message["type"])
            return {"type": "oeh_close_ack", "oeh_events": [{"kind": "attempt_closed", "payload": {}}]}
        def close(self):
            self.sent.append("socket_closed")
    evidence, official = _Evidence(), Official()
    transport = ReceiptTransport(official, evidence)
    assert transport.reset() == {"type": "reset_ack"}
    with pytest.raises(RuntimeError):
        transport.predict({"images": {}})
    transport.close_reason = "native_terminal"
    transport.close()
    assert evidence.rows == [("policy_identity", "oeh_policy.libero_server"),
                             ("endpoint_failure", "oeh_policy.libero_server"),
                             ("attempt_closed", "oeh_policy.libero_server")]
    assert official.sent == ["oeh_close", "socket_closed"]


@pytest.mark.asyncio
async def test_a_readiness_ping_connection_does_not_end_the_service():
    class Official:
        shut = False
        def _ckpt_contract(self):
            return {"representation": "eef"}
        def shutdown(self):
            self.shut = True
    service = LiberoService.__new__(LiberoService)
    service.official, service.runtime, service.closed, service.finished = Official(), None, False, None

    class Socket:
        def __init__(self, messages):
            self.messages, self.sent = list(messages), []
        def __aiter__(self):
            return self
        async def __anext__(self):
            if not self.messages:
                raise StopAsyncIteration
            return self.messages.pop(0)
        async def send(self, value):
            self.sent.append(__import__("json").loads(value))
    socket = Socket(['{"type": "ping"}'])
    await service.handle(socket)
    assert socket.sent == [{"type": "pong", "representation": "eef", "oeh_events": []}]
    assert not service.official.shut and not service.closed


def test_frozen_libero_config_names_embodiment_server_flags_and_campaign_path(tmp_path, monkeypatch):
    frozen, _, _ = _synthetic_frozen(tmp_path, "libero", "fast")
    assert frozen["embodiment"] == "single_arm_eef"
    check_client(frozen, ["benchmarks/libero/single_eval.py"])
    tampered = dict(frozen, native_step_limit=700)
    with pytest.raises(ValueError, match="record changed"):
        check_client(tampered, [])
    for key, value in (("embodiment", "dual_arm_ee16"), ("official_server", {"denoise_steps": 10})):
        template = {k: v for k, v in frozen.items() if k != "configuration_sha256"}
        template[key] = value
        with pytest.raises(ValueError, match="embodiment|server flags"):
            freeze_libero(template)
    path = tmp_path / "frozen.json"
    monkeypatch.setenv("OEH_EVAL_INTERNAL_CONFIG", __import__("json").dumps({"policy_config": str(path)}))
    assert resolve_config_path(None) == path.resolve()
    with pytest.raises(ValueError, match="differs"):
        resolve_config_path(str(tmp_path / "other.json"))


def _png():
    import io
    from PIL import Image
    stream = io.BytesIO()
    Image.new("RGB", (32, 24), (40, 90, 160)).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


@pytest.mark.asyncio
# The LIBERO-Plus run of this real-kernel path is the slow set's: the same code with the other benchmark.
@pytest.mark.parametrize("benchmark", ["libero", pytest.param("libero_plus", marks=pytest.mark.slow)])
async def test_synthetic_libero_hybrid_escalates_runs_a_primitive_and_returns_to_fast(
        benchmark, tmp_path, monkeypatch, scripted_codex, robosuite_python):
    """Real kernel + codex_exec wire; synthetic model, OSC plant and scripted Codex answers."""
    import json
    from libero_fixtures import Plant, mirror_convert

    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not kernel:
        pytest.skip("real kernel binary not supplied")
    providers, home = scripted_codex([
        {"mode": "move_relative", "phase": "grasp", "target": "black bowl", "execute_steps": 6,
         "delta_xyz": [0, 0, .02]},
        {"mode": "vla", "phase": "verify_grasp", "target": "black bowl", "execute_steps": 1,
         "subgoal": "lift the black bowl"}])
    # Frozen control rate 20 Hz; review/cooldown/stall shortened so a short fixture escalates.
    frozen, _, _ = _synthetic_frozen(tmp_path, benchmark, "hybrid", Path(kernel), providers, robosuite_python,
                                     {"review_period_s": .5, "cooldown_s": .25, "stall_window_s": 1,
                                      "stall_min_travel_m": 1e-6})
    monkeypatch.setattr("oeh_policy.libero_server.load_official_conversion", lambda *args: mirror_convert)

    class Official:
        def __init__(self):
            self.prompts = []
        def _ckpt_contract(self):
            return {"representation": "eef"}
        def reset(self):
            self.prompts.clear()
        def predict(self, payload):
            assert set(payload) == {"type", "images", "prompt", "state"}
            self.prompts.append(payload["prompt"])
            return {"action": [.2, 0, 0, 1, 0, 0, 0, 1, 0, 1], "step": len(self.prompts), "latency_ms": 1.0}
        def shutdown(self):
            pass

    official = Official()
    service = LiberoService(frozen, official_server=official)
    plant = Plant([0, 0, 1.0], lag=.5)
    task = "put the black bowl on the plate"
    steps = 26
    try:
        await service.reset()
        for step in range(steps):
            response = await service.predict({"type": "obs", "images": {"head_camera": _png(),
                "left_wrist_camera": _png()}, "prompt": task, "state": plant.eef10(),
                "oracle_success": "SECRET", "reward": "SECRET", "layout_id": "SECRET"})
            # The released client converts the raw EEF10 itself; the ticket must authorize it.
            native = mirror_convert(np.asarray(response["action"], dtype=np.float32))
            assert digest(native.tolist()) == response["oeh_ticket"]["action_sha256"]
            plant.step(native)
            state = plant.eef10()
            ack = await service.receipt({"type": "oeh_receipt", "ticket": response["oeh_ticket"],
                "action": native.tolist(), "terminal": step == steps - 1, "state": state,
                "state_sha256": digest(state)})
            assert ack["type"] == "oeh_receipt_ack"
    finally:
        await service.close("synthetic_test_end")
    events = service.runtime.events
    escalations = [e["payload"] for e in events if e["kind"] == "escalation"]
    assert [(e["reason"], e["native_step"], e["sim_time_s"]) for e in escalations] == \
        [("periodic_review", 10, .5), ("periodic_review", 20, 1.0)]
    calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2 == service.runtime.slow_calls
    for call in calls:
        prompt = call["prompt"]
        assert call["argv"].count("--image") == 2 and "gpt-6-sol" in call["argv"]
        assert 'model_reasoning_effort="high"' in call["argv"]
        assert "SECRET" not in prompt and "oracle" not in prompt and "layout_id" not in prompt
        for field in ('"achieved_eef10"', '"gripper_command"', '"escalation"', "agentview", "eye_in_hand"):
            assert field in prompt
    assert '"subgoal"' not in calls[0]["prompt"].split("# Conversation", 1)[1]  # none active yet
    # Rows 10-15 came from the primitive (no model call); after the vla decision the
    # subgoal replaced the prompt for every later fast decision.
    assert official.prompts == [task] * 14 + ["lift the black bowl"] * 6
    receipts = 0
    for event in events:
        if event["kind"] == "oeh_receipt":
            receipts += 1
        elif event["kind"] == "action_proposed":
            assert event["payload"]["index"] == receipts  # every row admitted just before its step
    raised = [e["payload"]["action"] for e in events if e["kind"] == "action_executed"][10:16]
    assert all(row[2] > 0 and row[0] == 0 for row in raised)  # the primitive lifts without the VLA's push
    assert service.runtime.method.phase == "verify_grasp"
    report = validate_attempt(Path(frozen["output"]))
    assert report["integrity_ok"], report
    assert report["executed_steps"] == steps
