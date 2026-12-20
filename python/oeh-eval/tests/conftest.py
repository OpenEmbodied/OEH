"""Hermetic Codex for every oeh-eval test.

The campaign's quota gate (`oeh_eval.codex_quota`) probes `codex app-server` before and after every Codex
condition's episode, so a test campaign with a hybrid condition would otherwise read the developer's own
`codex` and login, or seal preflight_failed where neither exists. Each test gets a fake Codex 0.155.1 first
on PATH and a fresh OEH_CODEX_HOME. The quota tests install their own fake and environment on top.

Also for every test: git without background maintenance (no_background_git_maintenance).
"""
import os
import sys

import pytest

# `--version`; a stdio `app-server` answering initialize and account/rateLimits/read with low usage (the
# exchange test_codex_quota.py checks in detail); and `exec --json` answering {"tool": null}, or the next
# intent from $CODEX_HOME/decisions.json like tests/fixtures/libero_fakes/codex.
FAKE_CODEX = r'''#!PYTHON
import json, os, re, sys
args = sys.argv[1:]
if args == ["--version"]:
    sys.exit(print("codex-cli 0.155.1"))
home = os.environ.get("CODEX_HOME", "")


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


if args[:1] == ["app-server"]:
    window = lambda used, minutes: {"usedPercent": used, "windowDurationMins": minutes, "resetsAt": 1790640000}
    codex = {"limitId": "codex", "limitName": None, "primary": window(1, 300), "secondary": window(2, 10080),
             "planType": "pro", "rateLimitReachedType": None}
    for line in sys.stdin:
        message = json.loads(line)
        if message.get("method") == "initialize":
            send({"id": message["id"], "result": {"userAgent": "oeh-eval-tests/0.155.1", "codexHome": home}})
        elif message.get("method") == "account/rateLimits/read":
            send({"id": message["id"], "result": {"ordinaryUsageAllowed": True, "rateLimits": codex,
                                                  "rateLimitsByLimitId": {"codex": codex}}})
    sys.exit(0)
if args[:1] != ["exec"]:
    sys.exit(2)
prompt = sys.stdin.read()
with open(os.path.join(home, "calls.jsonl"), "a") as stream:
    stream.write(json.dumps({"argv": args, "prompt": prompt}) + "\n")
answer = {"tool": None}
scripted = os.path.join(home, "decisions.json")
if os.path.exists(scripted):
    calls = sum(1 for _ in open(os.path.join(home, "calls.jsonl"))) - 1
    decisions = json.load(open(scripted))
    observation_id = re.search(r'"observation_id":"([a-f0-9]+)"', prompt)[1]
    answer = {"tool": "robot_oeh_manipulate",
              "arguments": {"observation_id": observation_id, **decisions[min(calls, len(decisions) - 1)]}}
for event in ({"type": "thread.started", "thread_id": "oeh-eval-tests"}, {"type": "turn.started"},
              {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": json.dumps(answer)}},
              {"type": "turn.completed", "usage": {"input_tokens": 900, "cached_input_tokens": 300,
               "output_tokens": 40, "reasoning_output_tokens": 25}}):
    print(json.dumps(event))
'''


@pytest.fixture(scope="session", autouse=True)
def hermetic_codex_session(tmp_path_factory):
    """Session-wide, so class-level fixtures (setUpClass campaigns) run under it too."""
    directory = tmp_path_factory.mktemp("fake-codex-bin")
    # A /bin/sh wrapper around the Python file, as the other fakes here do: a shebang naming sys.executable breaks
    # when the interpreter's path contains spaces (macOS reports "bad interpreter" and the probe seals preflight_failed).
    body = directory / "codex.py"
    body.write_text(FAKE_CODEX.replace("#!PYTHON\n", "", 1))
    program = directory / "codex"
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{body}" "$@"\n')
    program.chmod(0o755)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", f"{directory}{os.pathsep}{os.environ.get('PATH', '')}")
        patch.setenv("OEH_CODEX_HOME", str(tmp_path_factory.mktemp("codex-home")))
        yield directory


@pytest.fixture(autouse=True)
def hermetic_codex(hermetic_codex_session, tmp_path_factory, monkeypatch):
    """A fresh login directory per test (the fake `exec` logs its calls there)."""
    monkeypatch.setenv("OEH_CODEX_HOME", str(tmp_path_factory.mktemp("codex-home")))


@pytest.fixture(scope="session", autouse=True)
def no_background_git_maintenance():
    """Fixture checkouts are committed with git, and git 2.47 and later then start `git maintenance run --auto`
    detached in the background. A test that ends quickly can remove its temp directory while that process still
    writes into the checkout's .git (CI 2026-10-05, git 2.55: `OSError: Directory not empty: '.git'` in a
    LIBERO-Pro compile test's tearDown). Every git the tests start runs with auto-maintenance off."""
    count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(f"GIT_CONFIG_KEY_{count}", "maintenance.auto")
        patch.setenv(f"GIT_CONFIG_VALUE_{count}", "false")
        patch.setenv("GIT_CONFIG_COUNT", str(count + 1))
        yield
