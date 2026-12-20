"""RoboTwin honours first_decision_seconds end to end: the contract validates it, the runtime gives the episode's
first decision that budget (the VLA's warm-up) and later ones decision_seconds, and the endpoint bounds each call
the way oeh_policy.model does. The hybrid template's brain limit is the campaign's 180 s."""
import asyncio
import copy
import json
import os
from pathlib import Path
import re
import time

import pytest

from oeh_policy.model import Model
from oeh_policy.robotwin import RoboTwinContract
from oeh_policy.runtime import Runtime

from test_robotwin_hybrid import Arms, Backend, FixtureContract, hybrid_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
OFFICIAL_CONFIG = (Path(__file__).resolve().parents[2] /
                   "oeh-eval/tests/fixtures/robotwin/OpenWAM/benchmarks/robotwin/policy_config.yml")


class WarmingBackend(Backend):
    """Every inference takes `seconds`, as OpenWAM's first one does while it warms up."""

    def __init__(self, seconds):
        super().__init__()
        self.seconds = seconds

    def get_action(self):
        time.sleep(self.seconds)
        return super().get_action()


def fast_config(tmp_path, kernel, **budgets):
    cfg = hybrid_config(tmp_path, kernel, tmp_path / "unused-providers.yaml")
    for key in ("brain", "escalation", "primitives", "gripper_state_semantics"):
        cfg.pop(key)
    return {**cfg, "mode": "fast", **budgets}


def test_templates_give_the_first_decision_the_official_request_timeout_and_the_brain_180_s():
    hybrid = json.loads((EXAMPLES / "robotwin-hybrid.template.json").read_text())
    fast = json.loads((EXAMPLES / "robotwin-fast.template.json").read_text())
    official = int(re.search(r"(?m)^request_timeout:\s*(\d+)", OFFICIAL_CONFIG.read_text()).group(1))
    assert (hybrid["decision_seconds"], hybrid["first_decision_seconds"]) == (180, official) == (180, 300)
    assert fast["decision_seconds"] == official and "first_decision_seconds" not in fast  # 300 for every call
    assert hybrid["wall_seconds"] == fast["wall_seconds"] == 10800


@pytest.mark.parametrize("value", [0, -1, True, float("inf"), "300"])
def test_the_contract_validates_first_decision_seconds(tmp_path, value):
    cfg = hybrid_config(tmp_path, tmp_path / "kernel", tmp_path / "providers.yaml")
    assert "first_decision_seconds" not in RoboTwinContract().check_policy(cfg)  # optional, never injected
    assert RoboTwinContract().check_policy({**cfg, "first_decision_seconds": 300})["first_decision_seconds"] == 300
    with pytest.raises(ValueError, match="first_decision_seconds"):
        RoboTwinContract().check_policy({**cfg, "first_decision_seconds": value})


def test_the_robotwin_endpoint_bounds_each_call_as_the_model_does():
    from oeh_policy.robotwin_entry import RoboTwinEndpoint
    assert RoboTwinEndpoint._call is Model._call and RoboTwinEndpoint._timeout is Model._timeout
    endpoint = RoboTwinEndpoint.__new__(RoboTwinEndpoint)
    endpoint.cfg = {"mode": "hybrid", "decision_seconds": 180, "first_decision_seconds": 300}
    endpoint.runtime = None
    assert endpoint._timeout() == 4 * 180 + (300 - 180) + 15  # before and during the first decision
    endpoint.runtime = type("Started", (), {"calls": 1})()
    assert endpoint._timeout() == 4 * 180 + 15


@pytest.mark.slow  # two 3 s inferences against 6 s and 2 s budgets on a real kernel
@pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")
async def test_the_first_robotwin_decision_may_take_first_decision_seconds_and_a_later_one_may_not(tmp_path):
    cfg = fast_config(tmp_path, os.environ["OEH_TEST_KERNEL"], decision_seconds=2, first_decision_seconds=6)
    contract, arms = FixtureContract(), Arms()
    runtime = Runtime(copy.deepcopy(cfg), WarmingBackend(3), contract=contract)
    try:
        await runtime.start()
        await runtime.update_obs({"native": arms.native(), "instruction": "move object"})
        action = contract.validate_action(await runtime.next_action(), cfg["action_limits"])  # 3 s < 6 s
        ticket = await runtime.before_action(action)
        arms.take(action)
        await runtime.after_action(ticket, action, contract.project_state(arms.native()["endpose"]), False)
        await runtime.update_obs({"native": arms.native(), "instruction": "move object"})
        with pytest.raises(asyncio.TimeoutError):
            await runtime.next_action()  # the same 3 s is over a later decision's 2 s
    finally:
        await runtime.close()
    stopped = [event["payload"]["reason"] for event in runtime.events if event["kind"] == "execution_stopped"]
    assert stopped[0] == "decision_failed" and runtime.gate.step == 1
