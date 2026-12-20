"""The episode's first decision may take first_decision_seconds (model warm-up); later ones decision_seconds.
Also the Model RPC bound for hybrid calls (reviewer m2)."""
import asyncio
import os
import time
from types import SimpleNamespace

import pytest

from oeh_policy.contracts import validate_config
from oeh_policy.model import Model
from oeh_policy.runtime import Runtime

from test_runtime import execute


class WarmingBackend:
    """Every inference takes `seconds`, as OpenWAM's first one does while it warms up."""

    def __init__(self, inner, seconds):
        self.inner, self.seconds = inner, seconds

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def get_action(self):
        time.sleep(self.seconds)
        return self.inner.get_action()


@pytest.mark.slow  # two 3 s inferences against 6 s and 2 s budgets on a real kernel
@pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")
async def test_a_slow_first_decision_succeeds_and_a_slow_later_one_still_fails(config, observation, backend):
    config.update(decision_seconds=2, first_decision_seconds=6)
    runtime = Runtime(config, WarmingBackend(backend, 3))
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        rows = await runtime.get_action()  # 3 s > decision_seconds, < first_decision_seconds
        await execute(runtime, rows, observation)
        with pytest.raises(asyncio.TimeoutError):
            await runtime.get_action()  # the same 3 s is over budget for a later decision
    finally:
        await runtime.close()
    stopped = [e["payload"]["reason"] for e in runtime.events if e["kind"] == "execution_stopped"]
    assert stopped[0] == "decision_failed" and runtime.gate.step == 2


@pytest.mark.parametrize("value", [0, -1, True, float("inf"), "300"])
def test_first_decision_seconds_must_be_finite_and_positive(config, value):
    with pytest.raises(ValueError, match="first_decision_seconds"):
        validate_config({**config, "first_decision_seconds": value})


def test_first_decision_seconds_is_optional_and_not_injected(config):
    assert "first_decision_seconds" not in validate_config(config)  # frozen configs keep their hash
    assert validate_config({**config, "first_decision_seconds": 300})["first_decision_seconds"] == 300


def model(mode, runtime_calls=None, first=None):
    instance = Model.__new__(Model)
    instance.cfg = {"mode": mode, "decision_seconds": 180, **({"first_decision_seconds": first} if first else {})}
    instance.runtime = None if runtime_calls is None else SimpleNamespace(calls=runtime_calls)
    return instance


def test_the_rpc_bound_covers_fast_slow_and_fallback_decisions_in_hybrid():
    assert model("fast", 5)._timeout() == 195  # condition 2 unchanged
    assert model("hybrid", 5)._timeout() == 4 * 180 + 15
    assert model("fast", 0, first=300)._timeout() == 300 + 15
    assert model("hybrid", 0, first=300)._timeout() == 4 * 180 + 120 + 15
    assert model("hybrid", 1, first=300)._timeout() == 4 * 180 + 15
