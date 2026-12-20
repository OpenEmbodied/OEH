"""LIBERO's first decision may take first_decision_seconds; the released client's timeout follows it."""
import pytest

from oeh_policy.libero_client import ReceiptTransport
from oeh_policy.libero_config import freeze as freeze_libero
from oeh_policy.libero_eval import transport_timeout

from test_libero_boundary import _synthetic_frozen


def test_libero_client_timeout_covers_the_first_decision_then_steady_bounds():
    fast = {"mode": "fast", "decision_seconds": 180, "first_decision_seconds": 300}
    hybrid = {**fast, "mode": "hybrid"}
    assert (transport_timeout(fast), transport_timeout(fast, first=True)) == (195, 315)
    assert (transport_timeout(hybrid), transport_timeout(hybrid, first=True)) == (4 * 180 + 15, 4 * 180 + 135)
    assert transport_timeout({"mode": "fast", "decision_seconds": 300}, first=True) == 315  # absent: no extra

    class Official:
        timeout = 315.0

        def predict_once(self, payload):
            assert self.timeout == expected.pop(0)
            return {"type": "action"}

    expected = [315.0, 195.0, 195.0]
    transport = ReceiptTransport(Official(), steady_timeout=195.0)
    for _ in range(3):
        transport.predict({"prompt": "p"})
    assert not expected


@pytest.mark.parametrize("value", [0, -5, True, "300", float("nan")])
def test_libero_freeze_validates_first_decision_seconds(tmp_path, value):
    frozen, _, _ = _synthetic_frozen(tmp_path, "libero", "fast")
    assert frozen["first_decision_seconds"] == 300  # the template's official request_timeout
    template = {k: v for k, v in frozen.items() if k not in {
        "source_hashes", "checkpoint_sha256", "normalization_sha256", "training_config_sha256",
        "deploy_config_sha256", "kernel_sha256", "source_git", "benchmark_git", "policy_code_hashes",
        "configuration_sha256", "repository", "action_limits", "identity_files"}}
    with pytest.raises(ValueError, match="first_decision_seconds"):
        freeze_libero({**template, "first_decision_seconds": value})
