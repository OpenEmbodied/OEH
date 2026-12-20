"""The hybrid hotfix on the LIBERO single-arm and RoboTwin contracts: binarized grippers for the
oscillation stall, any phase at an escalation, and a failed slow decision that leaves no subgoal behind (real
kernel, scripted Codex)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from oeh_policy.contracts import digest
from oeh_policy.escalation import Escalation
from oeh_policy.libero_runtime import LiberoContract
from oeh_policy.libero_server import LiberoService
from oeh_policy.robotwin import RoboTwinContract

from test_libero_boundary import _png, _synthetic_frozen

CFG = {"control_hz": 20, "review_period_s": 15, "cooldown_s": 5, "stall_window_s": 2,
       "stall_min_travel_m": .01, "stall_gripper_reversals": 3}


def test_libero_gripper_is_binarized_at_zero_open_one():
    contract = LiberoContract("libero")
    state = [0, 0, 1, 1, 0, 0, 0, 1, 0, 1]
    commands = [contract.motion_features(state, [0] * 6 + [g])[1][0] for g in (-1, -.3, 0, .2, 1)]
    assert commands == [1.0, 1.0, 1.0, 0.0, 0.0]  # native -1 open, +1 close
    esc = Escalation(CFG)
    for step in range(40):  # jitter on the open side, 50 cm of travel: no stall of either kind
        esc.observe(step, *contract.motion_features([step * .0125] + state[1:], [0] * 6 + [-.9 - .1 * (step % 2)]))
    assert esc.decide(40) == (None, None)


def test_robotwin_grippers_are_binarized_at_half():
    contract = RoboTwinContract()
    state = {arm + "_endpose": [0, 0, 1, 1, 0, 0, 0] for arm in ("left", "right")}
    action = np.array([0, 0, 1, 1, 0, 0, 0, .49, 0, 0, 1, 1, 0, 0, 0, .93])
    assert contract.motion_features(state, action)[1] == [0.0, 1.0]
    esc = Escalation({**CFG, "control_hz": 250 / 15})
    for step in range(esc.window):  # continuous output jittering around 0.9 on both arms
        jitter = .9 + .05 * (-1) ** step
        row = action.copy()
        row[[7, 15]] = jitter
        moved = {arm: [.002 * step, 0, 1, 1, 0, 0, 0] for arm in ("left", "right")}
        esc.observe(step, *contract.motion_features({k + "_endpose": v for k, v in moved.items()}, row))
    assert esc.decide(esc.window) == (None, None)


def test_single_arm_hybrid_may_name_any_phase(tmp_path, robosuite_python):
    frozen, _, _ = _synthetic_frozen(tmp_path, "libero", "hybrid", libero_python=robosuite_python)
    contract = LiberoContract("libero")
    contract.validate_config(frozen)

    class Codec:
        def encode(self, row):
            return list(row)

    method = contract.make_method(frozen, Codec())
    intent = {"observation_id": "o", "mode": "wait", "phase": "carry", "target": "bowl", "execute_steps": 1}
    method.check_intent(intent)  # grasp -> carry skips verify_grasp in the slow-mode graph
    method.any_phase = False
    with pytest.raises(ValueError, match="observation checkpoint"):
        method.check_intent(intent)


@pytest.mark.asyncio
async def test_libero_failed_slow_subgoal_falls_back_without_leaving_the_subgoal(tmp_path, monkeypatch,
                                                                                scripted_codex, robosuite_python):
    from libero_fixtures import Plant, mirror_convert

    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not kernel:
        pytest.skip("real kernel binary not supplied")
    providers, home = scripted_codex([
        {"mode": "vla", "phase": "verify_grasp", "target": "black bowl", "execute_steps": 1,
         "subgoal": "lift the black bowl"}])
    frozen, _, _ = _synthetic_frozen(tmp_path, "libero", "hybrid", Path(kernel), providers, robosuite_python,
                                     {"review_period_s": .5, "cooldown_s": .25, "stall_window_s": 1,
                                      "stall_min_travel_m": 1e-6})
    monkeypatch.setattr("oeh_policy.libero_server.load_official_conversion", lambda *args: mirror_convert)

    class Official:
        """The model fails on the slow brain's subgoal prompt only."""

        def __init__(self):
            self.prompts = []

        def _ckpt_contract(self):
            return {"representation": "eef"}

        def reset(self):
            self.prompts.clear()

        def predict(self, payload):
            self.prompts.append(payload["prompt"])
            if payload["prompt"] != task:
                raise RuntimeError("synthetic model failure on the subgoal prompt")
            return {"action": [.2, 0, 0, 1, 0, 0, 0, 1, 0, 1], "step": len(self.prompts), "latency_ms": 1.0}

        def shutdown(self):
            pass

    task = "put the black bowl on the plate"
    official = Official()
    service = LiberoService(frozen, official_server=official)
    plant = Plant([0, 0, 1.0], lag=.5)
    steps = 14
    try:
        await service.reset()
        for step in range(steps):
            response = await service.predict({"type": "obs", "images": {"head_camera": _png(),
                "left_wrist_camera": _png()}, "prompt": task, "state": plant.eef10()})
            native = mirror_convert(np.asarray(response["action"], dtype=np.float32))
            plant.step(native)
            state = plant.eef10()
            await service.receipt({"type": "oeh_receipt", "ticket": response["oeh_ticket"],
                "action": native.tolist(), "terminal": step == steps - 1, "state": state,
                "state_sha256": digest(state)})
    finally:
        await service.close("synthetic_test_end")
    events = service.runtime.events
    failed = [e["payload"] for e in events if e["kind"] == "slow_decision_failed"]
    assert len(failed) == 1 and failed[0]["native_step"] == 10 and "RuntimeError" in failed[0]["reason"]
    assert [e["payload"] for e in events if e["kind"] == "return_to_fast"] == [{"native_step": 10, "after": "failed"}]
    # One failed subgoal prediction; every fast decision, before and after, used the task prompt.
    assert official.prompts == [task] * 10 + ["lift the black bowl"] + [task] * 4
    assert service.runtime.method.subgoal is None and service.runtime.method.phase == "grasp"
    assert [e["payload"]["reason"] for e in events if e["kind"] == "execution_stopped"] == ["synthetic_test_end"]
    assert len(json.loads(f"[{','.join((home / 'calls.jsonl').read_text().splitlines())}]")) == 1
