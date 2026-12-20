"""LIBERO and RoboTwin attempts on the GPU's shared OpenWAM service, end to end.

The service is the real `oeh_eval.shared_openwam` process over the fixture OpenWAM checkout's fake
`openwam/deploy/server.py`, started with the command `oeh-eval serve-openwam` builds from the campaign config, with a
stand-in `nvidia-smi` on its PATH. The attempt runs the real launcher and the pinned official client: preflight finds
the manifest and checks the service, the launcher leases a session, the official client talks to the session port,
and the campaign seals the session record, the `serving` event and the shared runtime-config entry.
"""
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import pytest

from libero_world import LiberoWorld

from oeh_eval import serving
from oeh_eval.campaign import run_campaign
from oeh_eval.libero import LiberoConfig
from oeh_eval.registry import load_config

L40S = ("NVIDIA L40S", "580.126.20")


def free_block(size: int = serving.INSTANCE_STRIDE) -> int:
    """A control port P with P .. P+size-1 free on every interface, below the ephemeral range (Linux 32768-60999,
    macOS 49152-65535): the service's session ports are P+1 .. P+N, and an ephemeral P let another test's client socket
    take one of them in between."""
    for _ in range(100):
        port, held = random.randrange(20000, 32000 - size), []
        try:
            for offset in range(size):
                held.append(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                held[-1].bind(("0.0.0.0", port + offset))
            return port
        except OSError:
            continue
        finally:
            for sock in held:
                sock.close()
    raise RuntimeError("no free block of ports below the ephemeral range")


def shared_condition(world: LiberoWorld, manifest_root: Path, **serving_changes) -> dict:
    condition = world.condition("openwam_direct")
    condition["compute"].update(policy_gpu_model=L40S[0], env_gpu_model=L40S[0], driver_version=L40S[1],
                                concurrency=2, serving={"mode": "shared", "sessions_per_gpu": 2,
                                                        "manifest_root": str(manifest_root), **serving_changes})
    return condition


def events(attempt: Path) -> list[dict]:
    return [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]


class ServiceHost:
    """A stand-in nvidia-smi and the shared service process, stopped (SIGTERM) after the test."""

    def host_setup(self, root: Path) -> None:
        self.root, self.service = root, None
        self.manifests = root / "serving"
        bin_dir = root / "bin"
        bin_dir.mkdir()
        smi = bin_dir / "nvidia-smi"
        smi.write_text(f"#!/bin/sh\necho '{L40S[0]}, {L40S[1]}, 46068 MiB, GPU-fixture'\n")
        smi.chmod(0o755)
        self.path = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        self.addCleanup(self.stop_service)

    def stop_service(self) -> None:
        if self.service is not None and self.service.poll() is None:
            self.service.send_signal(signal.SIGTERM)
            self.service.wait(15)

    def start_service(self, config: Path) -> dict:
        for tries in range(3):  # a block another test bound in between: the next one
            command = serving.service_command(config, port=free_block())
            log = (self.root / "service.log").open("wb")
            self.addCleanup(log.close)
            self.service = subprocess.Popen(command["argv"], cwd=command["cwd"], stdout=log, stderr=subprocess.STDOUT,
                                            env={**os.environ, **command["env"], "PATH": self.path})
            manifest = Path(command["manifest"])
            deadline = time.monotonic() + 30
            while not manifest.is_file() and self.service.poll() is None:
                self.assertLess(time.monotonic(), deadline, "the shared service wrote no manifest")
                time.sleep(0.1)
            if manifest.is_file():
                return command
            text = (self.root / "service.log").read_text()
            if "address already in use" not in text or tries == 2:
                self.fail(text[-3000:])
        raise AssertionError("unreachable")

    def assert_sealed_session(self, attempt: Path, row: dict, command: dict) -> dict:
        manifest = json.loads(Path(command["manifest"]).read_text())
        session = json.loads((attempt / serving.SESSION_FILE).read_text())
        self.assertTrue(session["lease"]["session"].startswith(row["attempt_id"] + ".r"))
        self.assertIn(session["lease"]["port"], manifest["service"]["session_ports"])
        self.assertIsNotNone(session["release"])
        [event] = [e["payload"] for e in events(attempt) if e["kind"] == "serving"]
        self.assertEqual(event["service_id"], manifest["service"]["service_id"])
        self.assertEqual(event["identity_sha256"], manifest["identity_sha256"])
        self.assertLessEqual(event["net_wall_seconds"], event["wall_seconds"])
        policy = json.loads((attempt / "runtime-config-policy.json").read_text())
        self.assertEqual((policy["entry"], policy["differences"]), ("openwam_shared_session", []))
        self.assertIn("openwam_session", json.loads((attempt / "seal.json").read_text())["attachments"])
        return manifest


class SharedLiberoTest(ServiceHost, unittest.TestCase):
    def setUp(self):
        pytest.importorskip("websockets")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "libero").mkdir()
        self.world = LiberoWorld(root / "libero", "libero")
        self.host_setup(root)

    def test_a_direct_attempt_leases_a_session_and_seals_its_serving_record(self):
        config_path = self.world.campaign({"openwam_direct": shared_condition(self.world, self.manifests)})
        command = self.start_service(config_path)
        manifest = json.loads(Path(command["manifest"]).read_text())
        identity = manifest["identity"]
        self.assertEqual((identity["flavor"], identity["max_sessions"], identity["gpu"]["name"]),
                         ("official", 2, L40S[0]))
        self.assertEqual(identity["server_view"]["ckpt_name"], "checkpoint_step_10690.safetensors")
        self.assertEqual(manifest["service"]["control_port"], command["control_port"])

        output = self.root / "out"
        report = run_campaign(LiberoConfig.load(config_path), output)
        [row] = report["attempts"]
        [attempt] = list((output / "attempts").iterdir())
        log = (attempt / "evidence/runner_log").read_text()
        self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
        self.assertIn("leased shared OpenWAM session", log)
        self.assert_sealed_session(attempt, row, command)

    def test_a_direct_attempt_leases_a_session_of_a_pool_service(self):
        """Base LIBERO through a named pool (an inference pod's service, advertised here on loopback)."""
        condition = shared_condition(self.world, self.manifests, service_pool="infer-libero")
        config_path = self.world.campaign({"openwam_direct": condition})
        with patch("oeh_eval.serving.advertised_host", lambda: "127.0.0.1"):
            command = self.start_service(config_path)
        self.assertEqual(Path(command["manifest"]).parent, self.manifests / "infer-libero")
        output = self.root / "out"
        report = run_campaign(LiberoConfig.load(config_path), output)
        [row] = report["attempts"]
        [attempt] = list((output / "attempts").iterdir())
        log = (attempt / "evidence/runner_log").read_text()
        self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
        self.assert_sealed_session(attempt, row, command)

    def test_oeh_fast_on_the_shared_session_matches_direct_action_for_action(self):
        kernel = os.environ.get("OEH_TEST_KERNEL")
        if not kernel:
            self.skipTest("set OEH_TEST_KERNEL to a built kernel")
        fast = self.world.freeze_oeh("fast", Path(kernel))
        oeh = self.world.condition("openwam_oeh_fast", fast)
        oeh["compute"] = shared_condition(self.world, self.manifests)["compute"]
        match = ["seed", "actual_layout", "initial_observation_sha256"]
        config_path = self.world.campaign(
            {"openwam_direct": shared_condition(self.world, self.manifests), "openwam_oeh_fast": oeh},
            comparisons=[{"id": "direct_vs_oeh_fast", "left": "openwam_direct", "right": "openwam_oeh_fast",
                          "match_on": match, "require_equal": ["policy.policy_dir", "policy.eval_env", "budgets"]}])
        command = self.start_service(config_path)
        output = self.root / "out"
        report = run_campaign(LiberoConfig.load(config_path), output)
        for row in report["attempts"]:
            attempt = output / "attempts" / row["attempt_id"]
            log = (attempt / "evidence/runner_log").read_text()
            self.assertEqual(row["status"], "completed", (row["status_reason"], log[-3000:]))
            self.assert_sealed_session(attempt, row, command)
        pairs = report["matched_comparisons"][str(self.world.settings()["protocol"]["seed"])]
        self.assertEqual(pairs["direct_vs_oeh_fast"]["status"], "matched", pairs)
        self.assertTrue(pairs["direct_vs_oeh_fast"]["action_parity_exact"])
        self.assertEqual(pairs["direct_vs_oeh_fast"]["action_counts"], [3, 3])
        attempt = next(output / "attempts" / row["attempt_id"] for row in report["attempts"]
                       if row["condition"] == "openwam_oeh_fast")
        log = (attempt / "evidence/runner_log").read_text()
        self.assertIn("--openwam-address ws://127.0.0.1:", log)
        timings = [json.loads(line)["payload"] for line in (attempt / "evidence/policy_events").read_text().splitlines()
                   if json.loads(line)["kind"] == "model_timing"]
        self.assertTrue(timings and all("openwam_serving" in timing for timing in timings), timings[:2])

    def test_preflight_refuses_without_a_service_or_with_a_different_one(self):
        config_path = self.world.campaign({"openwam_direct": shared_condition(self.world, self.manifests)})
        output = self.root / "none"
        [row] = run_campaign(LiberoConfig.load(config_path), output)["attempts"]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("does not exist (start it first)", row["status_reason"])

        self.start_service(config_path)
        bigger = self.world.campaign({"openwam_direct": shared_condition(self.world, self.manifests)},
                                     name="bigger.json")
        data = json.loads(bigger.read_text())
        data["conditions"]["openwam_direct"]["compute"]["serving"]["sessions_per_gpu"] = 4
        bigger.write_text(json.dumps(data))
        [row] = run_campaign(LiberoConfig.load(bigger), self.root / "bigger")["attempts"]
        self.assertEqual(row["status"], "preflight_failed")
        self.assertIn("serves 2 sessions", row["status_reason"])


class SharedRoboTwinTest(ServiceHost, unittest.TestCase):
    def setUp(self):
        pytest.importorskip("websockets")
        from unittest.mock import patch

        import robotwin_fixture as fx
        from test_robotwin import MISSING
        from oeh_eval import robotwin

        if MISSING:
            self.skipTest(f"RoboTwin client dependencies missing: {MISSING}")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.fx, self.host = fx, fx.build(root / "host")
        patcher = patch.object(robotwin, "PINNED_ROBOTWIN_COMMIT", self.host.commit)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.host_setup(root)

    def test_a_direct_attempt_writes_the_session_into_policy_config_and_starts_no_server(self):
        condition = self.fx.condition(self.host, "openwam_direct")
        condition["compute"].update(policy_gpu_model=L40S[0], env_gpu_model=L40S[0], driver_version=L40S[1],
                                    concurrency=2, serving={"mode": "shared", "sessions_per_gpu": 2,
                                                            "manifest_root": str(self.manifests)})
        path = self.fx.campaign(self.host, {"openwam_direct": condition}, self.root / "campaign.json")
        command = self.start_service(path)
        [row] = run_campaign(load_config(path), self.root / "out")["attempts"]
        self.assertEqual(row["status"], "completed", row["status_reason"])
        self.assertIs(row["native"]["success"], True)
        attempt = self.root / "out/attempts" / row["attempt_id"]
        manifest = self.assert_sealed_session(attempt, row, command)
        launcher = json.loads((attempt / "launcher.json").read_text())
        self.assertNotIn("server", launcher)
        self.assertIn(launcher["port"], manifest["service"]["session_ports"])
        config = (attempt / "robotwin-policy-config.yml").read_text()
        self.assertIn(f"port: {launcher['port']}", config)
