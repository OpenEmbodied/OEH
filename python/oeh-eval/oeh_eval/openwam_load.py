"""``oeh-eval openwam-load``: OpenWAM inference latency and throughput, replayed from recorded LIBERO attempts.

    oeh-eval openwam-load serve --openwam-root R --max-sessions N --ledger DIR -- <official server arguments>
    oeh-eval openwam-load replay --sidecar S [--sidecar S ...] --url ws://H:P [--url ...] --streams N --out DIR
    oeh-eval openwam-load summary DIR [--ledger LEDGER_DIR]
    oeh-eval openwam-load capacity --baseline L40S_RUN/summary.json --sidecar S --url ws://H:P [--url ...] --out DIR

`capacity` answers one question: with these servers (say 2 A100 80GB, two official servers per card, four URLs), how
many attempts can run at once while each call is still as fast as on one L40S serving one attempt? It replays 4, 8,
12, ... streams (spread evenly over the URLs) and stops at the first count whose median or p95 call latency is more
than `--tolerance` above the baseline's; the answer is the last count that passed.

No simulator and no teacher: each stream replays one recorded attempt's OpenWAM chunk requests over the official
wire, with the recorded time between them, so a server sees the arrival pattern a real attempt gives it. One replayed
call is `reset` then one `obs`: the reset empties the executor's action buffer, so the `obs` always runs
`engine.generate`, which is the call whose cost is measured. Several `--url`s spread the streams over several servers
(two independent services on one A100, say); on a shared service (`oeh_eval.shared_openwam`) each stream leases
a session `load-<i>` on the control port and sends its calls to the session's port.

Where the schedule comes from (LIBERO sidecars, ``oeh_eval.libero_evidence``):

- an OEH condition: the runtime's forwarded `model_call` events with method `vla_inference` and their `model_timing`,
  on the policy process's clock; a gap is the next inference's start minus this one's end, so it holds the teacher's
  turn and the simulator steps between chunks;
- the direct condition: the client's `model_call` rows longer than `--generate-ms` (the requests that ran a generate;
  the others pop the executor's buffer in well under a millisecond).

Each call's payload is the last client observation recorded before it, rebuilt from the attempt's PNG files. The
images change what the model sees, not the work it does: the input shape is fixed. `--gap-scale 0` sends calls back
to back, which measures the most a configuration can serve; 1 replays the recorded pace.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Iterable

CALL_SCHEMA = "oeh.openwam_load.call.v1"
SUMMARY_SCHEMA = "oeh.openwam_load.summary.v1"
SERVER_SOURCE = "oeh_policy.libero_server"


@dataclass(frozen=True)
class Call:
    payload: dict
    gap_s: float  # wait after this call's reply before sending the next


def _rows(sidecar: Path) -> list[dict]:
    return [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]


def _payload(row: dict, root: Path) -> dict:
    """The wire request the official client sent, from an `observation` row and its PNG files."""
    descriptor = row["payload"]["descriptor"]
    files = {item["label"]: item["path"] for item in row["payload"].get("files", [])}
    payload = {key: value for key, value in descriptor.items() if key != "images"}
    images = {}
    for slot, image in (descriptor.get("images") or {}).items():
        images[slot] = None if image is None else \
            base64.b64encode((root / files[f"images/{slot}"]).read_bytes()).decode("ascii")
    payload["images"] = images
    payload["type"] = "obs"
    return payload


def schedule(sidecar: Path, generate_ms: float = 100.0) -> list[Call]:
    """The chunk requests of one recorded attempt, in order, each with the gap that followed it."""
    rows, root = _rows(sidecar), sidecar.parent
    last_obs: dict | None = None
    runtime: list[tuple[str, dict, int]] = []  # (request id, observation row, start ns): policy process clock
    timing: dict[str, float] = {}
    client: list[tuple[dict, int, float]] = []  # (observation row, end ns, duration ms) per generating request
    for row in rows:
        kind, payload = row.get("kind"), row.get("payload") or {}
        if kind == "observation" and "descriptor" in payload:
            last_obs = row
        elif kind == "model_call" and row.get("source") == SERVER_SOURCE and payload.get("method") == "vla_inference":
            if last_obs is not None:
                runtime.append((payload["request_id"], last_obs, int(row["source_mono_ns"])))
        elif kind == "model_timing" and row.get("source") == SERVER_SOURCE:
            timing[payload.get("request_id")] = float(payload["duration_ms"])
        elif kind == "model_call" and row.get("source") is None and payload.get("method") == "predict":
            duration = float(payload.get("duration_ms") or 0)
            if duration >= generate_ms and last_obs is not None:
                client.append((last_obs, int(row["mono_ns"]), duration))
    if runtime:
        spans = [(obs, start, start + int(timing.get(rid, 0) * 1e6)) for rid, obs, start in runtime]
    else:
        spans = [(obs, end - int(ms * 1e6), end) for obs, end, ms in client]
    if not spans:
        raise ValueError(f"{sidecar}: no OpenWAM chunk requests recorded")
    calls = []
    for i, (obs, _start, end) in enumerate(spans):
        gap = max(0.0, (spans[i + 1][1] - end) / 1e9) if i + 1 < len(spans) else 0.0
        calls.append(Call(_payload(obs, root), gap))
    return calls


async def _session_url(index: int, url: str, stack) -> tuple[str, Any]:
    """The URL a stream's calls go to, and the control connection holding its lease. A shared service (its `pong`
    carries an identity) leases a session named `load-<index>`; a single-tenant official server is used as it is."""
    import websockets

    control = await stack.enter_async_context(websockets.connect(url, max_size=None, ping_interval=None))
    await control.send(json.dumps({"type": "ping"}))
    pong = json.loads(await control.recv())
    if pong.get("type") != "pong":
        raise RuntimeError(f"stream {index}: {url} did not answer ping")
    if "identity_sha256" not in pong:
        return url, None
    await control.send(json.dumps({"type": "lease", "attempt": f"load-{index}"}))
    lease = json.loads(await control.recv())
    if lease.get("type") != "lease_ack":
        raise RuntimeError(f"stream {index}: lease refused: {lease.get('code')}: {lease.get('message')}")
    host = url.split("://", 1)[1].rsplit(":", 1)[0]
    return f"ws://{host}:{lease['port']}", control


async def _stream(index: int, url: str, calls: list[Call], gap_scale: float, start_s: float,
                  out: list[dict], origin: float) -> None:
    import contextlib
    import websockets

    await asyncio.sleep(start_s)
    async with contextlib.AsyncExitStack() as stack:
        session, control = await _session_url(index, url, stack)
        ws = await stack.enter_async_context(websockets.connect(session, max_size=None, ping_interval=None))
        for number, call in enumerate(calls, 1):
            await ws.send(json.dumps({"type": "reset"}))
            if json.loads(await ws.recv()).get("type") != "reset_ack":
                raise RuntimeError(f"stream {index}: reset refused")
            sent = time.perf_counter()
            await ws.send(json.dumps(call.payload))
            reply = json.loads(await ws.recv())
            done = time.perf_counter()
            if reply.get("type") != "action":
                raise RuntimeError(f"stream {index} call {number}: {reply.get('code')}: {reply.get('message')}")
            out.append({"schema": CALL_SCHEMA, "stream": index, "url": url, "call": number,
                        "sent_s": round(sent - origin, 6), "done_s": round(done - origin, 6),
                        "client_ms": round((done - sent) * 1000, 3), "server_latency_ms": reply.get("latency_ms"),
                        "queue_ms": reply.get("queue_ms"), "gpu_ms": reply.get("gpu_ms")})
            await asyncio.sleep(call.gap_s * gap_scale)
        if control is not None:
            await control.send(json.dumps({"type": "release"}))
            await control.recv()


def replay(sidecars: list[Path], urls: list[str], streams: int, out: Path, *, calls: int | None = None,
           gap_scale: float = 1.0, stagger_s: float = 0.0, seed: int = 0, generate_ms: float = 100.0) -> dict:
    """Run `streams` replays at once (stream i: sidecar i mod n, url i mod m) and write `calls.jsonl`."""
    if streams < 1 or not sidecars or not urls:
        raise ValueError("need at least one stream, sidecar and url")
    schedules = [schedule(path, generate_ms)[:calls] for path in sidecars]
    rng = random.Random(seed)
    starts = [0.0 if i == 0 else rng.uniform(0, stagger_s) for i in range(streams)]
    rows: list[dict] = []

    async def run():
        origin = time.perf_counter()
        await asyncio.gather(*(_stream(i, urls[i % len(urls)], schedules[i % len(schedules)], gap_scale,
                                       starts[i], rows, origin) for i in range(streams)))

    asyncio.run(run())
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: row["sent_s"])
    (out / "calls.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                                     encoding="utf-8")
    plan = {"sidecars": [str(p) for p in sidecars], "urls": urls, "streams": streams, "calls": calls,
            "gap_scale": gap_scale, "stagger_s": stagger_s, "seed": seed, "generate_ms": generate_ms}
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summarize(out)


def _stats(values: Iterable[float]) -> dict | None:
    values = sorted(values)
    if not values:
        return None
    p95 = values[min(len(values) - 1, max(0, round(0.95 * len(values)) - 1))]
    return {"n": len(values), "median": round(statistics.median(values), 3), "p95": round(p95, 3),
            "max": round(values[-1], 3)}


def summarize(out: Path, ledger: Path | None = None) -> dict:
    """Client latency per call (all servers), plus queue wait and GPU time from a shared service's ledgers."""
    rows = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf-8").splitlines() if line]
    span = max(r["done_s"] for r in rows) - min(r["sent_s"] for r in rows) if rows else 0.0
    summary = {"schema": SUMMARY_SCHEMA, "calls": len(rows), "streams": len({r["stream"] for r in rows}),
               "wall_s": round(span, 3), "calls_per_s": round(len(rows) / span, 4) if span > 0 else None,
               "client_ms": _stats(r["client_ms"] for r in rows),
               "per_url": {url: _stats(r["client_ms"] for r in rows if r["url"] == url)
                           for url in sorted({r["url"] for r in rows})}}
    if ledger is not None:
        records = [json.loads(line) for path in sorted(ledger.glob("load-*.jsonl"))
                   for line in path.read_text(encoding="utf-8").splitlines() if line]
        summary["queue_ms"] = _stats(r["queue_ms"] for r in records)
        summary["gpu_ms"] = _stats(r["gpu_ms"] for r in records)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def capacity(baseline: dict, sidecars: list[Path], urls: list[str], out: Path, *, start: int, step: int,
             max_streams: int, tolerance: float = 0.05, **replay_options) -> dict:
    """The most streams whose call latency stays within `tolerance` of `baseline` (a summary), step by step."""
    limit = {key: baseline["client_ms"][key] * (1 + tolerance) for key in ("median", "p95")}
    steps, passed = [], None
    for streams in range(start, max_streams + 1, step):
        result = replay(sidecars, urls, streams, out / f"streams-{streams:03d}", **replay_options)
        ok = all(result["client_ms"][key] <= limit[key] for key in limit)
        steps.append({"streams": streams, "client_ms": result["client_ms"], "calls_per_s": result["calls_per_s"],
                      "within_baseline": ok})
        if not ok:
            break
        passed = streams
    answer = {"schema": "oeh.openwam_load.capacity.v1", "max_streams_within_baseline": passed,
              "baseline_client_ms": baseline["client_ms"], "limit_ms": limit, "tolerance": tolerance,
              "urls": urls, "steps": steps}
    out.mkdir(parents=True, exist_ok=True)
    (out / "capacity.json").write_text(json.dumps(answer, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return answer


def add_parser(sub) -> None:
    load = sub.add_parser("openwam-load", help="OpenWAM serving latency and throughput from recorded attempts")
    actions = load.add_subparsers(dest="action", required=True)
    serve = actions.add_parser("serve", help="the shared multi-session service (oeh_eval.shared_openwam)")
    serve.add_argument("--openwam-root", required=True)
    serve.add_argument("--server-sha256")
    serve.add_argument("--max-sessions", required=True)
    serve.add_argument("--ledger")
    serve.add_argument("--manifest")
    serve.add_argument("--warmup-obs")
    serve.add_argument("--gpu")
    serve.add_argument("official", nargs=argparse.REMAINDER, help="-- then the official server's arguments")
    run = actions.add_parser("replay", help="replay recorded chunk requests against one or more servers")
    run.add_argument("--sidecar", type=Path, action="append", required=True,
                     help="a LIBERO attempt's OEH_EVAL_EVENTS sidecar (repeatable; streams take them in turn)")
    run.add_argument("--url", action="append", required=True, help="ws://host:port (repeatable)")
    run.add_argument("--streams", type=int, required=True)
    run.add_argument("--calls", type=int, help="at most this many calls per stream")
    run.add_argument("--gap-scale", type=float, default=1.0, help="1 keeps the recorded gaps; 0 sends back to back")
    run.add_argument("--stagger-seconds", type=float, default=0.0, help="streams after the first start within this")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--generate-ms", type=float, default=100.0)
    run.add_argument("--ledger", type=Path, help="the shared service's ledger directory, for the summary")
    run.add_argument("--out", type=Path, required=True)
    cap = actions.add_parser("capacity", help="most streams these servers carry at the baseline's call latency")
    cap.add_argument("--baseline", type=Path, required=True, help="summary.json of the 1-stream reference run")
    cap.add_argument("--sidecar", type=Path, action="append", required=True)
    cap.add_argument("--url", action="append", required=True)
    cap.add_argument("--start", type=int, help="first stream count (default: one per URL)")
    cap.add_argument("--step", type=int, help="streams added per step (default: one per URL)")
    cap.add_argument("--max-streams", type=int, default=64)
    cap.add_argument("--tolerance", type=float, default=0.05, help="allowed slowdown of median and p95 (0.05: 5%%)")
    cap.add_argument("--calls", type=int, help="at most this many calls per stream")
    cap.add_argument("--gap-scale", type=float, default=1.0)
    cap.add_argument("--stagger-seconds", type=float, default=0.0)
    cap.add_argument("--seed", type=int, default=0)
    cap.add_argument("--generate-ms", type=float, default=100.0)
    cap.add_argument("--out", type=Path, required=True)
    summary = actions.add_parser("summary", help="summarize a replay directory")
    summary.add_argument("out", type=Path)
    summary.add_argument("--ledger", type=Path)


def _official(rest: list[str]) -> list[str]:
    """The official server's arguments: what follows the separating `--` (argparse may or may not keep it)."""
    return rest[1:] if rest[:1] == ["--"] else rest


def main(args) -> int:
    if args.action == "serve":
        from .shared_openwam import main as serve_main
        own = ["--openwam-root", args.openwam_root, "--max-sessions", args.max_sessions]
        own += ["--server-sha256", args.server_sha256] if args.server_sha256 else []
        for flag in ("ledger", "manifest", "warmup_obs", "gpu"):
            value = getattr(args, flag)
            own += [f"--{flag.replace('_', '-')}", value] if value is not None else []
        serve_main(own + ["--"] + _official(args.official))
        return 0
    if args.action == "replay":
        replay(args.sidecar, args.url, args.streams, args.out, calls=args.calls, gap_scale=args.gap_scale,
               stagger_s=args.stagger_seconds, seed=args.seed, generate_ms=args.generate_ms)
        result = summarize(args.out, args.ledger)
    elif args.action == "capacity":
        per_step = len(args.url)
        result = capacity(json.loads(args.baseline.read_text(encoding="utf-8")), args.sidecar, args.url, args.out,
                          start=args.start or per_step, step=args.step or per_step, max_streams=args.max_streams,
                          tolerance=args.tolerance, calls=args.calls, gap_scale=args.gap_scale,
                          stagger_s=args.stagger_seconds, seed=args.seed, generate_ms=args.generate_ms)
    else:
        result = summarize(args.out, args.ledger)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit("use: oeh-eval openwam-load ...")
