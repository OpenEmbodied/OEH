"""RoboTwin condition 3: EE16 adapter, wxyz handling, reviewed contract and real-kernel runs."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy.contracts import digest
from oeh_policy.evidence import validate_attempt
from oeh_policy.profiles import PLACEHOLDER
from oeh_policy.robotwin import RoboTwinContract, import_official_client
from oeh_policy.robotwin_freeze import freeze
from oeh_policy.robotwin_hybrid import (CONTROL_HZ, RoboTwinDualArmMethod, dual_to_ee16, ee16_to_dual,
                                        endpose_to_dual)
from oeh_policy.runtime import Runtime

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# XPolicyLab fa431ec's OpenWAM checkout: OEH_TEST_OPENWAM_ROOT (OPENWAM_SOURCE_ROOT is the older name). No default
# path: one developer's own path made these tests run on one machine and skip on every other (first CI, 2026-09-29).
SOURCE = Path(os.environ.get("OEH_TEST_OPENWAM_ROOT") or os.environ.get("OPENWAM_SOURCE_ROOT") or "/nonexistent")
QUARTER_TURN_Z = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # wxyz, transforms3d order
PRIMITIVES = {"chunk_rows": 32, "frame": "robotwin_world", "quaternion": "wxyz",
              "left_xyz_bounds": [[-1, .2], [-1, 1], [.5, 1.5]], "right_xyz_bounds": [[-.2, 1], [-1, 1], [.5, 1.5]],
              "bounds_source": "synthetic fixture"}


def endpose(left=(-.3, -.1, .9), right=(.3, -.1, .9), left_q=(1, 0, 0, 0), right_q=QUARTER_TURN_Z,
            left_grip=1., right_grip=1.):
    return {"left_endpose": [*left, *left_q], "left_gripper": left_grip,
            "right_endpose": [*right, *right_q], "right_gripper": right_grip}


def wxyz_matrix(q):
    """transforms3d.quaternions.quat2mat (w, x, y, z)."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def intent(mode, steps, phase="grasp", **extra):
    return {"observation_id": "current", "mode": mode, "phase": phase, "target": "bottle",
            "execute_steps": steps, **extra}


def hybrid_config(tmp_path, kernel, providers, escalation=None):
    return {"schema": "oeh.policy.v1", "benchmark": "robotwin", "embodiment": "dual_arm_ee16", "mode": "hybrid",
            "kernel": str(kernel), "repository": str(Path(__file__).resolve().parents[3]),
            "output": str(tmp_path / "attempt"), "model_id": "synthetic-openwam-fixture",
            "checkpoint_sha256": "a" * 64, "normalization_sha256": "b" * 64, "identity_files": {},
            "max_chunk_steps": 1, "native_step_limit": 400, "wall_seconds": 60, "decision_seconds": 20,
            "gripper_state_semantics": "previous_command", "data_kind": "synthetic",
            "action_limits": {"native_action": "ee16", "finite": True}, "primitives": copy.deepcopy(PRIMITIVES),
            "brain": {"provider": "codex", "model": "gpt-6-sol", "providers": str(providers), "max_calls": 4,
                      "max_tokens": 2048},
            "escalation": escalation or {"control_hz": CONTROL_HZ, "review_period_s": 15, "cooldown_s": 5,
                                         "stall_window_s": 2, "stall_min_travel_m": .01,
                                         "stall_gripper_reversals": 3},
            "robotwin": {}}


class FixtureContract(RoboTwinContract):
    """Reviewed policy contract; the pinned-source identity check needs the real checkouts."""

    def check_native(self, cfg):
        pass


def test_ee16_and_the_dual_arm_dict_round_trip_without_reordering_quaternions():
    native = np.array([-.3, -.1, .9, *QUARTER_TURN_Z, .4, .3, -.1, .9, 1, 0, 0, 0, 1], dtype=np.float32)
    dual = ee16_to_dual(native)
    np.testing.assert_array_equal(dual["left_ee_pose"][3:], np.float32(QUARTER_TURN_Z))  # wxyz stays wxyz
    assert dual["left_ee_joint_state"].tolist() == [np.float32(.4)]
    assert dual_to_ee16(dual).tobytes() == native.tobytes()
    state = RoboTwinContract().project_state(endpose())
    assert dual_to_ee16(endpose_to_dual(state)).tolist() == np.float32(
        [-.3, -.1, .9, 1, 0, 0, 0, 1, .3, -.1, .9, *QUARTER_TURN_Z, 1]).tolist()
    for bad in (native[:15], np.append(native[:15], np.nan)):
        with pytest.raises(ValueError):
            ee16_to_dual(bad)


def test_dual_arm_primitives_emit_native_ee16_rows_in_wxyz():
    method = RoboTwinDualArmMethod({"primitives": PRIMITIVES})
    state = RoboTwinContract().project_state(endpose())
    method.seed(state)
    rows = method.primitives(intent("move_relative", 4, arm="left", delta_xyz=[0, 0, .01]), state)
    assert len(rows) == 4 and all(row.dtype == np.float32 and row.shape == (16,) for row in rows)
    np.testing.assert_allclose(rows[-1][:3], [-.3, -.1, .91], atol=1e-6)
    for row in rows:  # orientation unchanged, right arm held, grippers keep the previous command
        np.testing.assert_allclose(row[3:7], [1, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(row[8:15], state["right_endpose"], atol=1e-6)
        assert row[7] == 1 and row[15] == 1
    # Home from a quarter turn about z: read as transforms3d wxyz, every row is a turn about z
    # that shrinks toward home (read as xyzw these rows would be turns about x instead).
    turned = RoboTwinContract().project_state(endpose(left_q=QUARTER_TURN_Z, left=(-.25, -.1, .9)))
    angles = []
    for row in method.primitives(intent("home", 32, phase="home"), turned):
        heading = wxyz_matrix(row[3:7]) @ [1, 0, 0]
        assert abs(heading[2]) < 1e-6 and abs(np.linalg.norm(heading) - 1) < 1e-5
        angles.append(np.arctan2(heading[1], heading[0]))
    assert np.pi / 2 > angles[0] > angles[-1] > 0 and np.all(np.diff(angles) < 0)
    method.acknowledged(dual_to_ee16({**endpose_to_dual(state), "right_ee_joint_state": np.float32([0])}))
    with pytest.raises(ValueError, match="open grippers"):
        method.primitives(intent("home", 4, phase="home"), state)
    far = RoboTwinContract().project_state(endpose(left=(.19, -.1, .9)))
    with pytest.raises(ValueError, match="workspace"):
        method.primitives(intent("move_relative", 4, arm="left", delta_xyz=[.02, 0, 0]), far)


def test_openwam_labels_robotwin_quaternions_xyzw_consistently_so_the_fast_path_round_trips():
    conversion = SOURCE / "benchmarks/utils/action_conversion.py"
    if not conversion.is_file():
        pytest.skip("pinned OpenWAM action conversion unavailable (set OEH_TEST_OPENWAM_ROOT)")
    sys.path.insert(0, str(SOURCE))
    try:
        from benchmarks.utils import action_conversion
    finally:
        sys.path.remove(str(SOURCE))
    pose = endpose(left_q=QUARTER_TURN_Z, right_q=[.5, .5, .5, .5])
    eef20 = action_conversion.robotwin_endpose_to_eef20d(pose["left_endpose"], pose["right_endpose"],
                                                         pose["left_gripper"], pose["right_gripper"])
    ee16 = action_conversion.eef20d_to_ee16d(eef20)
    for arm, offset in (("left", 0), ("right", 8)):
        quaternion = ee16[offset + 3:offset + 7]
        expected = np.asarray(pose[arm + "_endpose"][3:], dtype=np.float32)
        # Same four numbers in the same (native wxyz) positions, up to the double-cover sign.
        assert min(np.abs(quaternion - expected).max(), np.abs(quaternion + expected).max()) < 1e-6


def test_reviewed_contract_admits_hybrid_and_refuses_unfilled_or_mismatched_configs(tmp_path):
    cfg = hybrid_config(tmp_path, "k", tmp_path / "providers.json")
    contract = RoboTwinContract()
    bound = contract.check_policy(cfg)
    assert contract.hybrid and contract.persona_path.name == "method.txt" and contract.chunk_rows == 32
    assert contract.intent_schema(1)["properties"]["execute_steps"]["maximum"] == 32
    assert bound["escalation"]["control_hz"] == 250 / 15
    for change in ({"primitives": {**PRIMITIVES, "left_xyz_bounds": PLACEHOLDER}},
                   {"primitives": {**PRIMITIVES, "quaternion": "xyzw"}}, {"embodiment": "single_arm_eef"},
                   {"escalation": None}, {"brain": None}, {"gripper_state_semantics": "measured"},
                   {"max_chunk_steps": 2}):
        with pytest.raises(ValueError):
            RoboTwinContract().check_policy({**cfg, **change})
    fast = RoboTwinContract()
    fast.check_policy({**{k: v for k, v in cfg.items() if k not in {"brain", "escalation", "primitives"}},
                       "mode": "fast"})
    assert not fast.hybrid and fast.persona_path is None and fast.intent_schema(1)["properties"][
        "execute_steps"]["maximum"] == 1
    with pytest.raises(ValueError, match="cannot configure"):
        RoboTwinContract().check_policy({**cfg, "mode": "fast"})


def test_committed_template_stops_until_bounds_come_from_pinned_sources(tmp_path):
    template = json.loads((EXAMPLES / "robotwin-hybrid.template.json").read_text())
    with pytest.raises(ValueError, match="pinned sources"):
        RoboTwinContract().check_policy({**template, "checkpoint_sha256": "a" * 64,
                                         "normalization_sha256": "b" * 64, "identity_files": {}})
    # Without the pinned checkout (and its downloaded assets) the freeze stops before hashing anything; the
    # root is made absent explicitly so this also holds on the pod, where the template's paths exist.
    template["robotwin"]["root"] = str(tmp_path / "no-robotwin-checkout")
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template))
    with pytest.raises(ValueError, match="pinned sources"):
        freeze(path, tmp_path / "frozen.json")
    assert not (tmp_path / "frozen.json").exists()


class Arms:
    """A native EE target follower: the next endpose is the commanded EE16 (RoboTwin plans to it)."""

    def __init__(self):
        self.pose = endpose()

    def native(self):
        rgb = np.zeros((4, 5, 3), np.uint8)
        return {"observation": {"head_camera": {"rgb": rgb, "depth": "SECRET"}, "left_camera": {"rgb": rgb + 1},
                                "right_camera": {"rgb": rgb + 2}, "front_camera": {"rgb": rgb + 3}},
                "endpose": copy.deepcopy(self.pose), "success": "SECRET", "layout_id": "SECRET"}

    def take(self, action):
        a = np.asarray(action, dtype=float)
        self.pose = {"left_endpose": a[0:7].tolist(), "left_gripper": float(a[7]),
                     "right_endpose": a[8:15].tolist(), "right_gripper": float(a[15])}


class Backend:
    """The released path returns one EE16 per observation; here: the observed pose plus 2 mm in x."""

    def __init__(self):
        self.calls, self.instructions = 0, []

    def reset(self):
        pass

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        self.calls += 1
        self.instructions.append(self.obs["instruction"])
        row = dual_to_ee16(endpose_to_dual(self.obs["state"]))
        row[0] += .002
        row[8] += .002
        return [row]


DECISIONS = [{"mode": "move_relative", "phase": "grasp", "target": "bottle", "execute_steps": 4,
              "arm": "left", "delta_xyz": [0, 0, .01]},
             {"mode": "gripper", "phase": "grasp", "target": "bottle", "execute_steps": 3, "arm": "right",
              "opening": 0}]
# 250/15 Hz: a 0.59 s review lands on native steps 10 and 20.
SHORT = {"control_hz": CONTROL_HZ, "review_period_s": .59, "cooldown_s": .3, "stall_window_s": 1.2,
         "stall_min_travel_m": 1e-6, "stall_gripper_reversals": 3}


def check_codex_calls(home):
    calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 2
    for call in calls:
        prompt = call["prompt"]
        assert call["argv"].count("--image") == 3 and "gpt-6-sol" in call["argv"]
        assert "SECRET" not in prompt and "layout_id" not in prompt
        for field in ('"left_ee_pose"', '"right_ee_joint_state"', '"left_gripper_command"', '"escalation"',
                      "cam_head", "cam_left_wrist", "cam_right_wrist"):
            assert field in prompt
    return calls


def check_one_row_at_a_time(events):
    """Every row, slow chunk rows included, is authorized only after the previous receipt."""
    receipts = 0
    for event in events:
        if event["kind"] == "oeh_receipt":
            receipts += 1
        elif event["kind"] == "native_action_authorized":
            assert event["payload"]["step"] == receipts


async def test_robotwin_hybrid_real_kernel_serves_primitive_rows_per_callback_and_returns_to_fast(
        tmp_path, scripted_codex):
    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not kernel:
        pytest.skip("real kernel binary not supplied")
    providers, home = scripted_codex(DECISIONS)
    cfg = hybrid_config(tmp_path, kernel, providers, SHORT)
    backend, arms, steps = Backend(), Arms(), 26
    contract = FixtureContract()
    runtime = Runtime(cfg, backend, contract=contract)
    try:
        await runtime.start()
        for step in range(steps):
            await runtime.update_obs({"native": arms.native(), "instruction": "move object"})
            action = contract.validate_action(await runtime.next_action(), cfg["action_limits"])
            ticket = await runtime.before_action(action)
            arms.take(action)
            await runtime.after_action(ticket, action, contract.project_state(arms.native()["endpose"]),
                                       step == steps - 1)
    finally:
        await runtime.close()
    escalations = [(e["payload"]["reason"], e["payload"]["native_step"]) for e in runtime.events
                   if e["kind"] == "escalation"]
    assert escalations == [("periodic_review", 10), ("periodic_review", 20)]
    check_codex_calls(home)
    assert backend.calls == steps - 4 - 3  # primitive rows came from actions.Method, not the VLA
    executed = [np.asarray(e["payload"]["action"]) for e in runtime.events if e["kind"] == "action_executed"]
    np.testing.assert_allclose([row[2] for row in executed[10:14]], [.9025, .905, .9075, .91], atol=1e-6)
    assert [row[15] for row in executed[20:23]] == pytest.approx([2 / 3, 1 / 3, 0])  # right gripper ramp
    assert executed[23][15] == 0  # the VLA's next row starts from the closed gripper it now observes
    check_one_row_at_a_time(runtime.events)
    assert validate_attempt(Path(cfg["output"]))["integrity_ok"]


def test_robotwin_hybrid_through_the_official_callback_and_released_client(tmp_path, monkeypatch, scripted_codex):
    """robotwin_entry.eval + RoboTwinEndpoint over the pinned OpenWAM RoboTwin client and a real kernel."""
    client_path = SOURCE / "benchmarks/robotwin/openwam2robotwin_interface.py"
    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not client_path.is_file() or not kernel:
        pytest.skip("pinned OpenWAM RoboTwin client or kernel unavailable (set OEH_TEST_OPENWAM_ROOT)")
    from websockets.sync.server import serve
    from oeh_policy.robotwin_entry import RoboTwinEndpoint, eval as oeh_eval_callback

    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    import_official_client(client_path)
    monkeypatch.setattr(RoboTwinContract, "check_native", lambda self, cfg: None)
    providers, home = scripted_codex(DECISIONS)
    requests = []

    def handler(socket):
        for raw in socket:
            message = json.loads(raw)
            if message["type"] == "ping":
                socket.send(json.dumps({"type": "pong"}))
            elif message["type"] == "reset":
                socket.send(json.dumps({"type": "reset_ack"}))
            elif message["type"] == "obs":
                requests.append(message)
                # A model trained on consistently labelled data: its EEF20 is the observed
                # EEF20 moved 2 mm in x, so the released conversion returns native wxyz.
                action = list(message["state"])
                action[0] += .002
                action[10] += .002
                socket.send(json.dumps({"type": "action", "action": action}))

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        cfg = hybrid_config(tmp_path, kernel, providers, SHORT)
        cfg["output"] = str(tmp_path / "runtime")
        cfg["identity_files"] = {str(client_path.resolve()): "fixture"}
        cfg["robotwin"] = {"openwam_root": str(SOURCE), "official_client_path": str(client_path),
                           "host": "127.0.0.1", "port": port, "action_type": "ee", "send_state": True,
                           "state_dim": 20, "task_name": "adjust_bottle", "task_config": "demo_clean",
                           "seed": 0, "instruction_type": "unseen"}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(cfg))
        sidecar = tmp_path / "events.jsonl"
        sidecar.touch()  # oeh_eval.robotwin_client (the runner) creates the attempt sidecar before any policy code
        monkeypatch.setenv("OEH_POLICY_CONFIG", str(config_path))
        monkeypatch.setenv("OEH_EVAL_EVENTS", str(sidecar))
        monkeypatch.setenv("ROBOTWIN_RUN_ID", "synthetic-hybrid")
        model = RoboTwinEndpoint({key: value for key, value in cfg["robotwin"].items()
                                  if key not in {"openwam_root", "official_client_path"}})
        arms, steps = Arms(), 26

        class Env:
            task_name = "adjust_bottle"
            _oeh_last_setup_seed = 100000
            take_action_cnt = 0
            step_lim = 400
            eval_success = False
            scene = SimpleNamespace(get_all_actors=lambda: [SimpleNamespace(
                get_name=lambda: "fixture", get_pose=lambda: SimpleNamespace(p=[0, 0, 0], q=[1, 0, 0, 0]))])

            def get_instruction(self):
                return "move object"

            # What robotwin_entry reads after a step (native_endpose): get_obs() re-renders and can draw from np.random.
            robot = SimpleNamespace(get_left_gripper_val=lambda: arms.pose["left_gripper"],
                                    get_right_gripper_val=lambda: arms.pose["right_gripper"])

            def get_arm_pose(self, arm):
                return list(arms.pose[arm + "_endpose"])

            def get_obs(self):
                return arms.native()

            def take_action(self, action, action_type):
                assert action_type == "ee"
                arms.take(action)
                self.take_action_cnt += 1
                self.eval_success = self.take_action_cnt == steps

        env = Env()
        try:
            model.reset()
            while not env.eval_success:
                oeh_eval_callback(env, model, env.get_obs())
        finally:
            if not model.loop.is_closed():
                model.finish("test_cleanup")
            server.shutdown()
            thread.join(timeout=3)
    assert env.take_action_cnt == steps and len(requests) == steps - 7
    check_codex_calls(home)
    evidence = tmp_path / "runtime/synthetic-hybrid/hybrid"
    verdict = validate_attempt(evidence, sidecar)
    assert verdict["integrity_ok"], verdict
    runtime_events = [json.loads(line) for line in (evidence / "events.jsonl").read_text().splitlines()]
    check_one_row_at_a_time(runtime_events)
    submitted = [json.loads(line)["payload"] for line in sidecar.read_text().splitlines()
                 if json.loads(line)["kind"] == "native_action_submitted"]
    assert len(submitted) == steps
    for row in submitted:  # quaternions stay unit wxyz through fast and slow rows alike
        for offset in (3, 11):
            assert abs(np.linalg.norm(row["action"][offset:offset + 4]) - 1) < 1e-5
    assert digest(submitted[0]["action"]) == submitted[0]["sha256"]


def test_filled_hybrid_template_freezes_and_passes_the_pinned_source_preflight(tmp_path):
    """The committed pod template, paths filled; its workspace bounds come from the pinned files at freeze."""
    root = Path(os.environ.get("OEH_TEST_ROBOTWIN_ROOT", "/private/tmp/oeh-robotwin-source"))
    client = SOURCE / "benchmarks/robotwin/openwam2robotwin_interface.py"
    kernel = Path(__file__).resolve().parents[3] / "target/debug/oeh"
    if not (root / "script/eval_policy.py").exists() or not client.is_file() or not kernel.is_file() or \
            not (root / "assets/embodiments/aloha-agilex/config.yml").is_file():
        pytest.skip("pinned RoboTwin checkout with its downloaded aloha-agilex assets, OpenWAM sources or built "
                    "kernel unavailable")
    import hashlib
    from oeh_policy.robotwin_bounds import derive_bounds
    template = json.loads((EXAMPLES / "robotwin-hybrid.template.json").read_text())
    checkpoint, normalizer, providers = (tmp_path / "fixture.safetensors", tmp_path / "normalization_stats.npy",
                                         tmp_path / "providers.yaml")
    checkpoint.write_bytes(b"synthetic fixture; not model weights")
    normalizer.write_bytes(b"synthetic fixture; not normalization")
    providers.write_text("providers:\n  codex: {api_mode: codex_exec, env: OEH_CODEX_HOME, program: codex}\n")
    template.update(model_id="synthetic-fixture", repository=str(Path(__file__).resolve().parents[3]),
                    kernel=str(kernel), output=str(tmp_path / "runtime"))
    template["brain"]["providers"] = str(providers)
    template["robotwin"].update({
        "root": str(root), "openwam_root": str(SOURCE), "official_client_path": str(client),
        "official_wrapper_path": str(SOURCE / "benchmarks/robotwin/eval_policy_wrapper.py"),
        "checkpoint_file": str(checkpoint), "normalization_file": str(normalizer),
        "expected_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "expected_normalization_sha256": hashlib.sha256(normalizer.read_bytes()).hexdigest()})
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template))
    frozen = freeze(path, tmp_path / "frozen.json")
    assert frozen["mode"] == "hybrid" and frozen["native_step_limit"] == 900  # stack_bowls_two
    derived = derive_bounds(root, "stack_bowls_two", "demo_clean")
    for key in ("left_xyz_bounds", "right_xyz_bounds", "bounds_source"):
        assert frozen["primitives"][key] == derived[key]
    assert {str(item.resolve()) for item in derived["files"]} <= set(frozen["identity_files"])
    assert frozen["brain"]["provider_declaration"] == {"api_mode": "codex_exec", "env": "OEH_CODEX_HOME",
                                                       "program": "codex"}
    contract = RoboTwinContract()
    contract.validate_config(json.loads((tmp_path / "frozen.json").read_text()))
    assert contract.hybrid and {str(providers.resolve()), str(contract.persona_path)} <= set(frozen["identity_files"])
    with pytest.raises(ValueError, match="provider_declaration differs"):
        RoboTwinContract().validate_config({**frozen, "brain": {**frozen["brain"], "provider_declaration": {
            "api_mode": "codex_exec", "env": "OTHER_HOME", "program": "codex"}}})
    providers.write_text(providers.read_text() + "# changed after freeze\n")
    with pytest.raises(ValueError, match="identity mismatch"):
        RoboTwinContract().validate_config(frozen)
