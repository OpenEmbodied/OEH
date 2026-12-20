"""The policy server's "no further episode" report (oeh_eval.runtime_config.report_policy_fatal)."""
import json

from oeh_eval import runtime_config


def test_the_first_fatal_reason_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("OEH_EVAL_EVENTS", str(tmp_path / "attempt/policy-events.jsonl"))
    path = runtime_config.report_policy_fatal("policy runtime failed to start: RuntimeError: kernel startup failed")
    assert path == tmp_path / "attempt" / runtime_config.FATAL_FILE
    assert runtime_config.report_policy_fatal("reset after this policy server's one episode") is None
    report = json.loads(path.read_text())
    assert report["reason"] == "policy runtime failed to start: RuntimeError: kernel startup failed"
    assert report["entry"] == "openwam_model" and report["schema"] == runtime_config.SCHEMA


def test_without_an_attempt_sidecar_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("OEH_EVAL_EVENTS", raising=False)
    monkeypatch.chdir(tmp_path)
    assert runtime_config.report_policy_fatal("reset after this policy server's one episode") is None
    assert list(tmp_path.iterdir()) == []
