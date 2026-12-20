import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pytest

from oeh_eval.campaign import run_campaign
from oeh_eval.codex_quota import CodexQuotaError, evaluate, probe, weekly_window
from oeh_eval.robodojo import RoboDojoConfig

import test_robodojo as robodojo_fixture

RESETS = 1790640000
RESETS_ISO = "2026-09-29T00:00:00Z"
SLOW = robodojo_fixture.CONDITIONS[2]

# A fake Codex 0.155.1: `--version`, and a stdio `app-server` that answers the v2 JSON-RPC lines the way
# codex-rs/app-server does (no "jsonrpc" field, notifications between answers). It only answers
# account/rateLimits/read after the `initialized` notification, so the client's handshake is checked too.
FAKE_CODEX = r'''#!PYTHON
import json, os, sys, time
from pathlib import Path

state = Path(os.environ["FAKE_CODEX_STATE"])


def log(entry):
    with (state / "log.jsonl").open("a") as stream:
        stream.write(json.dumps(entry) + "\n")


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


log({"argv": sys.argv[1:], "codex_home": os.environ.get("CODEX_HOME"), "pid": os.getpid()})
if sys.argv[1:] == ["--version"]:
    print("codex-cli 0.155.1")
    sys.exit(0)
if sys.argv[1:] != ["app-server", "--listen", "stdio://"]:
    sys.exit(2)
calls = state / "calls"
index = int(calls.read_text()) if calls.exists() else 0
calls.write_text(str(index + 1))
answers = json.loads((state / "answers.json").read_text())
answer = answers[min(index, len(answers) - 1)]
initialized = False
for line in sys.stdin:
    message = json.loads(line)
    log({"received": message})
    method = message.get("method")
    if method == "initialize":
        send({"id": message["id"], "result": {"userAgent": "oeh-eval/0.155.1 (fake)",
              "codexHome": answer.get("codex_home", os.environ["CODEX_HOME"]),
              "platformFamily": "unix", "platformOs": "linux"}})
        send({"method": "remoteControl/status/changed", "params": {"status": "disabled"}})
    elif method == "initialized":
        initialized = True
    elif method == "account/rateLimits/read":
        if not initialized:
            send({"id": message["id"], "error": {"code": -32600, "message": "Not initialized"}})
        elif answer.get("hang"):
            time.sleep(600)
        elif "exit" in answer:
            sys.exit(answer["exit"])
        elif "error" in answer:
            send({"id": message["id"], "error": answer["error"]})
        else:
            print("stdout noise that is not JSON-RPC", flush=True)
            send({"method": "account/rateLimits/updated", "params": {"rateLimits": answer["result"]["rateLimits"]}})
            send({"id": message["id"], "result": answer["result"]})
    else:
        send({"id": message.get("id"), "error": {"code": -32601, "message": "method not found"}})
'''


def window(used, minutes, resets=RESETS):
    return {"usedPercent": used, "windowDurationMins": minutes, "resetsAt": resets}


def rate_limits(weekly, five_hour=10, *, extra=None, allowed=None, reached=None, weekly_minutes=10080):
    """GetAccountRateLimitsResponse as codex-rs/app-server-protocol/src/protocol/v2/account.rs defines it."""
    codex = {"limitId": "codex", "limitName": None, "normalModelSlug": None,
             "primary": window(five_hour, 300, RESETS - 2 * 86400),
             "secondary": window(weekly, weekly_minutes),
             "credits": {"hasCredits": False, "unlimited": False, "balance": None},
             "individualLimit": None, "spendControlReached": None, "planType": "pro",
             "rateLimitReachedType": reached}
    return {"result": {"ordinaryUsageAllowed": allowed, "rateLimits": codex,
                       "rateLimitsByLimitId": {"codex": codex, **(extra or {})},
                       "rateLimitResetCredits": None, "accountId": None, "rateLimitUpsell": None}}


def bucket(limit_id, name, weekly):
    return {"limitId": limit_id, "limitName": name, "normalModelSlug": None, "primary": None,
            "secondary": window(weekly, 10080), "credits": None, "individualLimit": None,
            "spendControlReached": None, "planType": "pro", "rateLimitReachedType": None}


class FakeCodex:
    def __init__(self, root: Path):
        self.bin, self.state, self.home = root / "fake-bin", root / "fake-codex", root / "codex-home"
        for path in (self.bin, self.state, self.home):
            path.mkdir()
        # A /bin/sh wrapper around the Python file: a shebang naming sys.executable breaks when its path has spaces.
        body = self.bin / "codex.py"
        body.write_text(FAKE_CODEX.replace("#!PYTHON\n", "", 1))
        script = self.bin / "codex"
        script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{body}" "$@"\n')
        script.chmod(0o755)

    def answer(self, *answers):
        (self.state / "answers.json").write_text(json.dumps(list(answers)))
        (self.state / "calls").unlink(missing_ok=True)
        (self.state / "log.jsonl").unlink(missing_ok=True)

    def env(self, **extra):
        return {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "FAKE_CODEX_STATE": str(self.state),
                "OEH_CODEX_HOME": str(self.home), **extra}

    def log(self):
        path = self.state / "log.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def app_servers(self):
        return [entry for entry in self.log() if entry.get("argv", [None])[:1] == ["app-server"]]

    def received(self):
        return [entry["received"] for entry in self.log() if "received" in entry]


class CodexQuotaProbeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fake = FakeCodex(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def probe(self, *answers, **kwargs):
        self.fake.answer(*answers)
        with patch.dict(os.environ, self.fake.env()):
            return probe(self.fake.home, **kwargs)

    def test_probe_speaks_the_documented_exchange_and_reads_both_windows(self):
        result = self.probe(rate_limits(42, 17))
        self.assertEqual(self.fake.received(), [
            {"id": 1, "method": "initialize",
             "params": {"clientInfo": {"name": "oeh-eval", "title": None, "version": "0.1.0"}}},
            {"method": "initialized"},
            {"id": 2, "method": "account/rateLimits/read", "params": {"excludeResetCreditDetails": True}},
        ])
        self.assertEqual([entry["argv"] for entry in self.fake.log() if "argv" in entry],
                         [["--version"], ["app-server", "--listen", "stdio://"]])
        self.assertTrue(all(entry["codex_home"] == str(self.fake.home.resolve())
                            for entry in self.fake.log() if "argv" in entry))
        self.assertEqual(result["codex_version"], "codex-cli 0.155.1")
        self.assertEqual(result["plan_type"], "pro")
        self.assertEqual(result["weekly"], {"limit_id": "codex", "window": "secondary",
                                            "source": "windowDurationMins == 10080", "used_percent": 42,
                                            "window_minutes": 10080, "resets_at": RESETS,
                                            "resets_at_iso": RESETS_ISO})
        self.assertEqual(result["five_hour"]["used_percent"], 17)
        self.assertEqual(result["five_hour"]["resets_at_iso"], "2026-09-27T00:00:00Z")
        self.assertEqual(evaluate(result, 85)["refusals"], [])

    def test_weekly_window_is_the_10080_minute_one_else_secondary(self):
        week, day, unknown = ({"used_percent": used, "window_minutes": minutes, "resets_at": None,
                               "resets_at_iso": None} for used, minutes in ((70, 10080), (5, 1440), (60, None)))
        self.assertEqual(weekly_window({"primary": week, "secondary": day})["used_percent"], 70)
        fallback = weekly_window({"primary": day, "secondary": unknown})
        self.assertEqual((fallback["window"], fallback["used_percent"]), ("secondary", 60))
        self.assertIn("no 10080-minute window", fallback["source"])
        self.assertIsNone(weekly_window({"primary": day, "secondary": None}))

    def test_only_ordinary_usage_and_the_models_own_bucket_bind(self):
        result = self.probe(rate_limits(40, extra={"codex_sol": bucket("codex_sol", "gpt-6-sol", 90),
                                                   "codex_other": bucket("codex_other", "other-model", 99)}))
        self.assertEqual(sorted(result["limits"]), ["codex", "codex_other", "codex_sol"])
        self.assertEqual(evaluate(result, 85)["refusals"], [])
        gate = evaluate(result, 85, "gpt-6-sol")
        self.assertEqual(gate["binding_limits"], ["codex", "codex_sol"])
        self.assertEqual(gate["refusals"], [f"codex_weekly_quota_above_85pct (used 90%, resets {RESETS_ISO}, "
                                            "limit codex_sol)"])

    def test_backend_usage_verdict_blocks_below_the_threshold(self):
        gate = evaluate(self.probe(rate_limits(20, allowed=False, reached="rate_limit_reached")), 85)
        self.assertEqual(gate["refusals"], ["codex_usage_blocked (ordinaryUsageAllowed=false, "
                                            "codex rateLimitReachedType=rate_limit_reached)"])

    def test_failures_raise_codex_quota_error(self):
        no_weekly = rate_limits(10)
        no_weekly["result"]["rateLimits"]["secondary"] = None
        cases = {
            "account/rateLimits/read failed: -32600 codex account authentication required to read rate limits":
                {"error": {"code": -32600, "message": "codex account authentication required to read rate limits"}},
            "exited (rc 3) before answering account/rateLimits/read": {"exit": 3},
            "reports CODEX_HOME '/elsewhere'": {"codex_home": "/elsewhere", **rate_limits(10)},
            "rateLimits has no weekly window": no_weekly,
        }
        for message, answer in cases.items():
            with self.subTest(message), self.assertRaisesRegex(CodexQuotaError, re.escape(message)):
                self.probe(answer)
        with self.assertRaisesRegex(CodexQuotaError, "--version` failed"):
            probe(self.fake.home, program=str(self.root / "no-such-codex"))
        with self.assertRaisesRegex(CodexQuotaError, "not a directory"):
            probe(self.root / "missing-home")

    @pytest.mark.slow  # 1.5 s probe timeout plus the app-server's 3 s EOF grace before SIGTERM
    def test_timeout_kills_the_app_server(self):
        with self.assertRaisesRegex(CodexQuotaError, r"no answer to account/rateLimits/read within 1.5 s"):
            self.probe({"hang": True}, timeout=1.5)
        pid = self.fake.app_servers()[0]["pid"]
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_cli_prints_the_probe_and_the_gate(self):
        self.fake.answer(rate_limits(88))
        done = subprocess.run([sys.executable, "-m", "oeh_eval.cli", "codex-quota", "--codex-home",
                               str(self.fake.home), "--model", "gpt-6-sol"],
                              env={**os.environ, **self.fake.env()}, capture_output=True, text=True, check=True)
        printed = json.loads(done.stdout)
        self.assertTrue(printed["ok"])
        self.assertEqual(printed["weekly"]["used_percent"], 88)
        self.assertEqual(printed["gate"]["refusals"], [f"codex_weekly_quota_above_85pct (used 88%, resets {RESETS_ISO})"])
        self.fake.answer({"exit": 4})
        failed = subprocess.run([sys.executable, "-m", "oeh_eval.cli", "codex-quota"],
                                env={**os.environ, **self.fake.env()}, capture_output=True, text=True)
        self.assertEqual(failed.returncode, 1)
        self.assertFalse(json.loads(failed.stdout)["ok"])


class CodexQuotaCampaignTest(unittest.TestCase):
    """The campaign gate on the RoboDojo fixture campaign (fake runner and native judge)."""

    def setUp(self):
        robodojo_fixture.RoboDojoIntegrationTest.setUp(self)
        self.fake = FakeCodex(self.root)

    def tearDown(self):
        robodojo_fixture.RoboDojoIntegrationTest.tearDown(self)

    def codex_condition(self, **model):
        data = json.loads(self.config_path.read_text())
        data["conditions"][SLOW]["model"].update({"gpt_model_id": "gpt-6-sol",
                                                  "gpt_provider": "codex 0.155.1 (codex exec, reasoning high)",
                                                  "codex_weekly_quota_max_percent": 85, **model})
        self.config_path.write_text(json.dumps(data))

    def run_campaign(self, name, *answers, **env):
        self.fake.answer(*answers)
        with patch.dict(os.environ, self.fake.env(**env)):
            return run_campaign(RoboDojoConfig.load(self.config_path), self.root / name)

    def events(self, name, row):
        path = self.root / name / "attempts" / row["attempt_id"] / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_gate_passes_below_threshold_and_logs_quota_after_each_episode(self):
        self.codex_condition()
        report = self.run_campaign("pass", rate_limits(40), rate_limits(41, 12), rate_limits(41, 12),
                                   rate_limits(43, 15))
        self.assertEqual([row["status"] for row in report["attempts"]], ["completed"] * 6)
        self.assertEqual(len(self.fake.app_servers()), 4)  # before and after each Codex episode, nothing else
        slow = sorted((row for row in report["attempts"] if row["condition"] == SLOW), key=lambda row: row["seed"])
        self.assertEqual([(row["codex_quota"]["before"]["weekly_used_percent"],
                           row["codex_quota"]["after"]["weekly_used_percent"],
                           row["codex_quota"]["weekly_used_percent_delta"]) for row in slow],
                         [(40, 41, 1), (41, 43, 2)])
        self.assertEqual(slow[0]["codex_quota"]["before"]["weekly_resets_at"], RESETS_ISO)
        self.assertEqual(slow[0]["codex_quota"]["before"]["max_used_percent"], 85)
        self.assertEqual(slow[1]["codex_quota"]["after"]["five_hour_used_percent"], 15)
        self.assertTrue(all(row["codex_quota"] is None for row in report["attempts"] if row["condition"] != SLOW))
        kinds = [event["kind"] for event in self.events("pass", slow[0])]
        self.assertLess(kinds.index("codex_quota"), kinds.index("run_started"))
        self.assertEqual(kinds[kinds.index("run_stopped") + 1], "codex_quota")
        before = next(event["payload"] for event in self.events("pass", slow[0]) if event["kind"] == "codex_quota")
        self.assertEqual((before["phase"], before["gate"]["refusals"], before["codex_version"]),
                         ("before", [], "codex-cli 0.155.1"))

    def test_gate_refuses_a_new_codex_episode_above_threshold(self):
        self.codex_condition()
        report = self.run_campaign("refuse", rate_limits(91))
        slow = [row for row in report["attempts"] if row["condition"] == SLOW]
        self.assertEqual([row["status"] for row in slow], ["preflight_failed"] * 2)
        self.assertEqual({row["status_reason"] for row in slow},
                         {f"codex_weekly_quota_above_85pct (used 91%, resets {RESETS_ISO})"})
        self.assertTrue(all("run_started" not in [event["kind"] for event in self.events("refuse", row)]
                            for row in slow))
        self.assertEqual(len(self.fake.app_servers()), 2)  # no episode, so no after-probe
        self.assertEqual(slow[0]["codex_quota"]["before"]["weekly_used_percent"], 91)
        self.assertIsNone(slow[0]["codex_quota"]["after"])
        self.assertEqual(report["conditions"][SLOW]["preflight_failed"], 2)
        self.assertEqual(report["conditions"][robodojo_fixture.CONDITIONS[1]]["completed"], 2)

    def test_threshold_is_frozen_per_condition(self):
        self.codex_condition(codex_weekly_quota_max_percent=95)
        report = self.run_campaign("frozen-95", rate_limits(91))
        self.assertEqual({row["status"] for row in report["attempts"]}, {"completed"})
        self.codex_condition(codex_weekly_quota_max_percent=150)
        report = self.run_campaign("invalid", rate_limits(10))
        slow = [row for row in report["attempts"] if row["condition"] == SLOW]
        self.assertTrue(all(row["status_reason"].startswith("codex_quota_config_invalid") for row in slow))
        self.assertEqual(self.fake.app_servers(), [])

    def test_probe_failure_seals_preflight_failed(self):
        self.codex_condition()
        denied = {"error": {"code": -32600, "message": "codex account authentication required to read rate limits"}}
        for name, env, reason in (
                ("probe-error", {}, "codex_quota_probe_failed: account/rateLimits/read failed: -32600 codex "
                                    "account authentication required to read rate limits"),
                ("no-home", {"OEH_CODEX_HOME": ""}, "codex_quota_probe_failed: OEH_CODEX_HOME is not set")):
            with self.subTest(name):
                report = self.run_campaign(name, denied, **env)
                slow = [row for row in report["attempts"] if row["condition"] == SLOW]
                self.assertEqual([row["status"] for row in slow], ["preflight_failed"] * 2)
                self.assertTrue(all(row["status_reason"].startswith(reason) for row in slow))
                self.assertFalse(slow[0]["codex_quota"]["before"]["ok"])
                self.assertEqual(report["conditions"][robodojo_fixture.CONDITIONS[0]]["completed"], 2)

    def test_failed_after_probe_is_recorded_without_changing_status(self):
        self.codex_condition()
        report = self.run_campaign("after-failed", rate_limits(40), {"exit": 1}, rate_limits(40), {"exit": 1})
        slow = [row for row in report["attempts"] if row["condition"] == SLOW]
        self.assertEqual([row["status"] for row in slow], ["completed"] * 2)
        after = slow[0]["codex_quota"]["after"]
        self.assertFalse(after["ok"])
        self.assertIn("exited (rc 1)", after["error"])
        self.assertIsNone(slow[0]["codex_quota"]["weekly_used_percent_delta"])

    def test_conditions_without_codex_never_probe(self):
        report = self.run_campaign("no-codex", {"exit": 9})
        self.assertEqual({row["status"] for row in report["attempts"]}, {"completed"})
        self.assertEqual(self.fake.log(), [])
        self.assertTrue(all(row["codex_quota"] is None for row in report["attempts"]))

    def test_policy_sidecar_cannot_supply_the_quota_probe(self):
        script = self.benchmark / "scripts/robodojo.sh"
        script.write_text(script.read_text() + '''
if [[ "$OEH_EVAL_CONDITION" == openwam_alpha_oeh_fast ]]; then
  printf '{"kind":"codex_quota","payload":{"phase":"after","ok":true}}\\n' >> "$OEH_EVAL_EVENTS"
fi
''')
        report = self.run_campaign("forged", {"exit": 9})
        fast = [row for row in report["attempts"] if row["condition"] == robodojo_fixture.CONDITIONS[1]]
        self.assertEqual({row["status"] for row in fast}, {"invalid_evidence"})
        self.assertIn("Codex quota probe", fast[0]["status_reason"])


class CodexQuotaIdentityTest(unittest.TestCase):
    def test_every_adapter_hashes_the_quota_gate_into_its_campaign_identity(self):
        """The gate runs in every Codex attempt, so a change to it is a change to what an attempt executes."""
        from oeh_eval import libero, robodojo, robotwin
        for adapter in (robodojo, libero, robotwin):
            self.assertIn("codex_quota", adapter.EXECUTION_MODULES, adapter.__name__)
            self.assertTrue((Path(adapter.__file__).parent / "codex_quota.py").is_file())


if __name__ == "__main__":
    unittest.main()
