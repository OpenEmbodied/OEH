"""registry.applied exports a lock's launch variables in place of the operator's, PYTHONPATH included, and restores them:
a lock starts on its own (decoupling charter §9.9), and a lock that misses a package fails wherever it runs."""
import os

from oeh_eval.registry import applied


def test_applied_replaces_every_variable_and_restores_it(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/ops/oeh-eval:/ops/oeh-policy")
    monkeypatch.setenv("OPENWAM_ROOT", "/stray")
    monkeypatch.delenv("OEH_CODEX_HOME", raising=False)
    with applied({"PYTHONPATH": "/lock/oeh-plugins:/lock/oeh-policy", "OEH_CODEX_HOME": "/home/codex", "OPENWAM_ROOT": "/lock/openwam"}):
        assert os.environ["PYTHONPATH"] == "/lock/oeh-plugins:/lock/oeh-policy"  # not merged with the operator's
        assert os.environ["OPENWAM_ROOT"] == "/lock/openwam"
        assert os.environ["OEH_CODEX_HOME"] == "/home/codex"
    assert os.environ["PYTHONPATH"] == "/ops/oeh-eval:/ops/oeh-policy"
    assert os.environ["OPENWAM_ROOT"] == "/stray"
    assert "OEH_CODEX_HOME" not in os.environ
