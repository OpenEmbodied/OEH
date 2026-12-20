"""`oeh-eval openwam-load` replays a recorded LIBERO attempt's OpenWAM chunk requests at the recorded pace.

Two sidecar shapes, as oeh_eval.libero_evidence and oeh_policy.libero_client write them: the direct condition's
client `model_call` rows (only the long ones ran a generate), and an OEH condition's forwarded runtime
`vla_inference` calls with their `model_timing`, on the policy process's clock.
"""
import base64
import json
import threading
import time
import types

import pytest

from oeh_eval.openwam_load import SERVER_SOURCE, replay, schedule, summarize
from oeh_eval.shared_openwam import Ledger, OfficialFlavor, SharedServer

MS = 1_000_000


def write_sidecar(directory, rows_after_obs):
    """One sidecar: each item is (observation index, rows recorded after that observation)."""
    (directory / "policy-observations").mkdir(parents=True)
    rows = []
    for index, after in rows_after_obs:
        png = f"png-{index}".encode()
        path = f"policy-observations/{index:07d}-head_camera.png"
        (directory / path).write_bytes(png)
        rows.append({"kind": "observation", "mono_ns": 0, "payload": {
            "index": index, "descriptor": {"images": {"head_camera": {"png_sha256": "x", "bytes": len(png)},
                                                      "left_wrist_camera": None},
                                           "prompt": "put the bowl on the plate", "state": [index] * 10},
            "files": [{"path": path, "label": "images/head_camera", "sha256": "x", "bytes": len(png)}]}})
        rows.extend(after)
    sidecar = directory / "events.jsonl"
    sidecar.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return sidecar


def client_call(end_ms, duration_ms):
    return {"kind": "model_call", "mono_ns": end_ms * MS, "payload": {"method": "predict", "duration_ms": duration_ms}}


def runtime_call(rid, start_ms, duration_ms):
    return [{"kind": "model_call", "source": SERVER_SOURCE, "source_mono_ns": start_ms * MS, "mono_ns": 0,
             "payload": {"method": "vla_inference", "request_id": rid}},
            {"kind": "model_call", "source": SERVER_SOURCE, "source_mono_ns": start_ms * MS + 5, "mono_ns": 0,
             "payload": {"method": "codex", "request_id": "teacher"}},
            {"kind": "model_timing", "source": SERVER_SOURCE, "source_mono_ns": 0, "mono_ns": 0,
             "payload": {"request_id": rid, "duration_ms": duration_ms}}]


def test_direct_schedule_keeps_only_generating_requests_and_the_gaps_between_them(tmp_path):
    sidecar = write_sidecar(tmp_path, [(0, [client_call(4000, 4000)]), (1, [client_call(4100, 0.3)]),
                                       (2, [client_call(9000, 3900)]), (3, [client_call(9050, 0.2)])])
    calls = schedule(sidecar)
    assert len(calls) == 2
    assert calls[0].gap_s == pytest.approx((9000 - 3900 - 4000) / 1000)
    assert calls[1].gap_s == 0
    first = calls[0].payload
    assert first["type"] == "obs" and first["prompt"] == "put the bowl on the plate" and first["state"] == [0] * 10
    assert base64.b64decode(first["images"]["head_camera"]) == b"png-0" and first["images"]["left_wrist_camera"] is None
    assert calls[1].payload["state"] == [2] * 10


def test_oeh_schedule_reads_the_runtime_inferences_and_skips_teacher_calls(tmp_path):
    sidecar = write_sidecar(tmp_path, [(0, runtime_call("vla:1", 1000, 4000)), (1, []),
                                       (2, runtime_call("vla:2", 30000, 4100))])
    calls = schedule(sidecar)
    assert [c.payload["state"][0] for c in calls] == [0, 2]
    assert calls[0].gap_s == pytest.approx(25.0)  # the teacher's turn and the steps in between


def test_an_attempt_without_chunk_requests_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no OpenWAM chunk requests"):
        schedule(write_sidecar(tmp_path, [(0, [client_call(10, 0.2)])]))


class Engine:
    def __init__(self, delay):
        self.delay, self.busy = delay, threading.Lock()
        self.architecture = types.SimpleNamespace(repr_contract={"representation": "eef"})

    def generate(self, conditions):
        assert self.busy.acquire(blocking=False), "two engine calls overlapped"
        try:
            time.sleep(self.delay)
            return {"actions": [[float(conditions["observation"]["state"][0])] * 10]}
        finally:
            self.busy.release()


class PolicyServer:
    """The official serving path, reduced: one buffer per server, a generate when it is empty."""

    def __init__(self, engine, cfg):
        self.engine, self.cfg, self.buffer = engine, cfg, None

    def _init_policy(self):
        self.buffer = self.buffer if self.buffer is not None else []

    def _ckpt_contract(self):
        return {"representation": "eef"}

    def predict(self, obs):
        start = time.monotonic()
        if not self.buffer:
            self.buffer.extend(self.engine.generate({"observation": obs})["actions"])
        return {"action": self.buffer.pop(0), "latency_ms": (time.monotonic() - start) * 1000}

    def reset(self):
        self.buffer.clear()


WIRE = types.SimpleNamespace(OBS="obs", RESET="reset", PING="ping", ACTION="action", RESET_ACK="reset_ack",
                             PONG="pong", ERROR="error", ERR_UNKNOWN_TYPE="unknown_message_type",
                             ERR_OBS_VALIDATION="obs_validation_error", ERR_INTERNAL="internal_error",
                             MAX_MESSAGE_BYTES=32 * 1024 * 1024, ObsValidationError=ValueError)


def service(engine_delay, sessions, ledger=None):
    return SharedServer(OfficialFlavor(PolicyServer(Engine(engine_delay), {}), WIRE), sessions, Ledger(ledger))


def serving(shared):
    """Run `shared` on free ports in a thread of its own; returns its control URL and the stop function."""
    import asyncio

    loop, stop = asyncio.new_event_loop(), {}

    def run():
        asyncio.set_event_loop(loop)
        stop["event"] = asyncio.Event()
        loop.run_until_complete(shared.serve("127.0.0.1", 0, stop["event"]))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert shared.ready.wait(5)

    def finish():
        loop.call_soon_threadsafe(stop["event"].set)
        thread.join(5)
    return f"ws://127.0.0.1:{shared.control_port}", finish


def test_four_streams_on_one_shared_server_queue_and_the_summary_splits_wait_from_compute(tmp_path):
    pytest.importorskip("websockets")

    sidecar = write_sidecar(tmp_path / "attempt", [(i, [client_call(1000 * (i + 1), 300)]) for i in range(3)])
    ledger = tmp_path / "ledger"
    shared = service(0.05, 4, ledger)
    url, finish = serving(shared)
    try:
        replay([sidecar], [url], 4, tmp_path / "out", gap_scale=0)
    finally:
        finish()
    rows = [json.loads(line) for line in (tmp_path / "out" / "calls.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and {r["stream"] for r in rows} == {0, 1, 2, 3}
    summary = summarize(tmp_path / "out", ledger)
    assert summary["calls"] == 12 and summary["gpu_ms"]["n"] == 12
    assert summary["gpu_ms"]["median"] >= 45
    assert summary["queue_ms"]["max"] >= 45  # four streams at once: someone waited for the engine
    assert summary["client_ms"]["max"] >= summary["gpu_ms"]["median"]
    assert max(r["queue_ms"] for r in rows) >= 45 and all(r["gpu_ms"] >= 45 for r in rows)  # the replies say so too
    assert not shared.sessions  # every stream released its lease
    assert json.loads((tmp_path / "out" / "plan.json").read_text())["streams"] == 4


def test_serve_hands_its_own_options_and_the_official_arguments_to_the_shared_server(monkeypatch):
    import argparse
    from oeh_eval import openwam_load, shared_openwam

    seen = []
    monkeypatch.setattr(shared_openwam, "main", seen.append)
    parser = argparse.ArgumentParser()
    openwam_load.add_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["openwam-load", "serve", "--openwam-root", "/ow", "--max-sessions", "4",
                              "--ledger", "/l", "--", "--config", "d.yaml", "--port", "9000"])
    assert openwam_load.main(args) == 0
    assert seen == [["--openwam-root", "/ow", "--max-sessions", "4", "--ledger", "/l",
                     "--", "--config", "d.yaml", "--port", "9000"]]


def test_capacity_stops_at_the_first_stream_count_slower_than_the_one_stream_baseline(tmp_path):
    pytest.importorskip("websockets")
    from oeh_eval.openwam_load import capacity

    sidecar = write_sidecar(tmp_path / "attempt", [(i, [client_call(1000 * (i + 1), 300)]) for i in range(6)])
    urls, finishes = zip(*(serving(service(0.05, 16)) for _ in range(2)))
    urls = list(urls)
    try:
        baseline = replay([sidecar], urls[:1], 1, tmp_path / "baseline", gap_scale=0)
        # Two servers, one engine each: two streams run side by side; four make each engine serve two back to back.
        answer = capacity(baseline, [sidecar], urls, tmp_path / "cap", start=2, step=2, max_streams=8,
                          tolerance=0.5, gap_scale=0)
    finally:
        for finish in finishes:
            finish()
    assert answer["max_streams_within_baseline"] == 2
    assert [s["within_baseline"] for s in answer["steps"]] == [True, False]
    assert json.loads((tmp_path / "cap" / "capacity.json").read_text())["max_streams_within_baseline"] == 2
