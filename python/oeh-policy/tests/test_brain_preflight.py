"""A hybrid episode refuses to start without the Codex login directory or the pinned Codex (reviewer m5)."""
import json
import os
from pathlib import Path

import pytest

from oeh_policy import brain_preflight
from oeh_policy.runtime import Runtime

VERSION = "#!/bin/sh\n[ \"$1\" = --version ] && echo 'codex-cli {version}'\n"


def codex(tmp_path, monkeypatch, version="0.155.1", name="codex", home=True, program=None):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / name).write_text(VERSION.format(version=version))
    (bindir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    if home:
        (tmp_path / "codex_home").mkdir(exist_ok=True)
        monkeypatch.setenv("OEH_CODEX_HOME", str(tmp_path / "codex_home"))
    else:
        monkeypatch.delenv("OEH_CODEX_HOME", raising=False)
    providers = tmp_path / "providers.yaml"
    providers.write_text("providers:\n  codex: { api_mode: codex_exec, env: OEH_CODEX_HOME, program: %s, "
                         "reasoning_effort: high }\n  openai: { api_mode: responses, base_url: http://x, env: K }\n"
                         % (program or "codex"))
    return {"provider": "codex", "model": "gpt-6-sol", "providers": str(providers), "max_calls": 40}


def test_the_pinned_codex_with_a_login_directory_passes(tmp_path, monkeypatch):
    checked = brain_preflight.check(codex(tmp_path, monkeypatch))
    assert checked["version"] == "codex-cli 0.155.1" and checked["program"].endswith("/codex")


def test_the_repository_providers_file_declares_the_checked_program(tmp_path, monkeypatch):
    brain = codex(tmp_path, monkeypatch)
    brain["providers"] = str(Path(__file__).resolve().parents[3] / "providers/default.yaml")
    assert brain_preflight.check(brain)["login_env"] == "OEH_CODEX_HOME"


@pytest.mark.parametrize("change, message", [
    ({"home": False}, "OEH_CODEX_HOME must name an existing Codex login directory"),
    ({"program": "codex-not-installed"}, "not on PATH"),
    ({"version": "0.153.4"}, "not the pinned Codex 0.155.1"),
    ({"version": "0.155.10"}, "not the pinned Codex 0.155.1"),
])
def test_a_missing_login_program_or_version_fails_closed(tmp_path, monkeypatch, change, message):
    with pytest.raises(RuntimeError, match=message):
        brain_preflight.check(codex(tmp_path, monkeypatch, **change))


def test_other_wires_are_not_codex_checked(tmp_path, monkeypatch):
    brain = {**codex(tmp_path, monkeypatch, home=False), "provider": "openai"}
    assert brain_preflight.check(brain) == {"provider": "openai", "api_mode": "responses"}
    with pytest.raises(RuntimeError, match="not declared"):
        brain_preflight.check({**brain, "provider": "nobody"})


async def test_runtime_start_fails_before_the_kernel(config, backend, tmp_path, monkeypatch):
    kernel = tmp_path / "not-started-kernel"
    kernel.write_bytes(b"never executed")
    config.update(mode="hybrid", kernel=str(kernel), brain=codex(tmp_path, monkeypatch, home=False),
                  escalation={"control_hz": 1, "review_period_s": 3, "cooldown_s": 1, "stall_window_s": 3,
                              "stall_min_travel_m": 1e-6, "stall_gripper_reversals": 3})
    runtime = Runtime(config, backend)
    with pytest.raises(RuntimeError, match="OEH_CODEX_HOME"):
        await runtime.start()
    assert runtime.kernel is None and backend.resets == 0
    failed = [e["payload"] for e in runtime.events if e["kind"] == "brain_preflight_failed"]
    assert failed and "OEH_CODEX_HOME" in failed[0]["reason"]
    await runtime.close("preflight_failed")
    closed = [json.loads(line) for line in Path(config["output"], "events.jsonl").read_text().splitlines()]
    assert closed[-1]["kind"] == "attempt_closed" and closed[-1]["payload"]["reason"] == "preflight_failed"


def claude(tmp_path, monkeypatch, token="sk-ant-oat01-test", version="2.1.288 (Claude Code)"):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "claude").write_text(f"#!/bin/sh\n[ \"$1\" = --version ] && echo '{version}'\n")
    (bindir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    if token:
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", token)
    else:
        monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    brain = {"provider": "claude-code", "model": "claude-opus-5-5", "max_calls": 40,
             "providers": str(Path(__file__).resolve().parents[3] / "providers/default.yaml")}
    return brain


def test_claude_code_with_a_subscription_token_passes(tmp_path, monkeypatch):
    checked = brain_preflight.check(claude(tmp_path, monkeypatch))
    assert checked["api_mode"] == "claude_code_exec" and checked["login_env"] == "CLAUDE_CODE_OAUTH_TOKEN"
    assert checked["program"].endswith("/claude") and "sk-ant" not in json.dumps(checked)


@pytest.mark.parametrize("change, message", [
    ({"token": ""}, "CLAUDE_CODE_OAUTH_TOKEN must hold a Claude subscription token"),
    ({"version": "1.0.0"}, "not Claude Code"),
])
def test_claude_code_without_a_token_or_the_cli_fails_closed(tmp_path, monkeypatch, change, message):
    with pytest.raises(RuntimeError, match=message):
        brain_preflight.check(claude(tmp_path, monkeypatch, **change))
