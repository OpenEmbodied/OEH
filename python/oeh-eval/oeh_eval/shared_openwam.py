"""One OpenWAM engine per GPU, shared by several attempts (later: several robots), each in a session of its own.

    python -m oeh_eval.shared_openwam --openwam-root R --max-sessions N [--ledger DIR] [--manifest FILE] \\
        [--warmup-obs OBS.json] [--gpu K] -- <the official openwam.deploy.server arguments>
    python -m oeh_eval.shared_openwam --flavor xpolicylab --model-cfg '{...}' --port P --max-sessions N ...

The official arguments are the ones the direct condition hands its own server (`libero_openwam.server_argv`), so the
official `build_server_from_config` builds and loads the engine exactly once, as it does there. The official `--port`
becomes the control port P; sessions get ports P+1 .. P+N.

    control port P      ping -> pong with the service identity; lease {attempt} -> lease_ack {port}; release
    session port P+k    the official protocol: ping / reset / obs, served by the session's own official PolicyServer
    engine thread       the only thread that calls engine.generate (and the warm-up), in arrival order

- A session is a lease. `lease` builds a fresh official `PolicyServer` (its own `WAMPolicy` with the per-episode
  action buffer, its own `ObsPreprocessor`) and binds it to a free session port; for the attempt that is a new
  official server with warm weights. The lease lasts as long as the control connection that took it: `release`, or a
  dropped connection (an attempt killed at its wall), frees the port. A full service answers `sessions_full`.
- The session outlives its client connections: the official client reconnects once and resends `obs`
  (`benchmarks/utils/transport.py` `_roundtrip`), and a reconnect lands on the same `PolicyServer` with its buffer, as
  it does on the single-tenant server. A session port without a lease answers `ping` only.
- Each session runs its server's `predict` / `reset` on a thread of its own, in message order, so decoding images
  and popping the action buffer never wait for another session's generate; only `engine.generate` goes through the
  engine thread. The official sync server makes every generate on its event-loop thread (`server.py:249-252`) and the
  deploy config compiles idm and tri_system with CUDA graphs, whose torch bookkeeping is thread-local: one engine
  thread keeps that as it was. The optional warm-up (one recorded `obs`, on the engine thread, before the ports open)
  moves compilation out of every attempt.
- Every `action` reply keeps the official fields and adds `queue_ms` (waiting for the engine thread), `gpu_ms`
  (generate wall time; the actions are already on the host, so it includes the GPU sync) and `generated`. The
  official `latency_ms` includes the queue. The ledger keeps one line per generate, per session.
- The identity (flavor, the arguments `build_server_from_config` received, server.py's sha256, the GPU, the session
  cap, the warm-up observation) is hashed into `identity_sha256`; `pong`, `lease_ack` and the manifest carry it, and
  a launcher compares it with its campaign before it runs anything. Ports, pid, start time and the random
  `service_id` are kept apart: they change on every start.

The xpolicylab flavor (RoboDojo) loads XPolicyLab's official OpenWAM `Model` once instead and serves its engine
the same way; a session request carries the payloads the client's own copy of that adapter encoded
(`XPolicyLabFlavor`, `oeh_policy.openwam_protocol.remote_xpolicylab_model`).

No batching: one request is one `generate` with the official arguments. At OpenWAM-Official a8992b6 a call takes its
seed from the request (default 42, deploy/engine.py:345) and resets the DiT cache first (:317), so its result does
not depend on which session ran before it. The design is docs/shared-openwam/eval-design.md.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import re
import signal
import sys
import threading
import time
from typing import Any, Callable
import uuid

CALL_SCHEMA = "oeh.shared_openwam.call.v2"
IDENTITY_SCHEMA = "oeh.shared_openwam.identity.v1"
MANIFEST_SCHEMA = "oeh.shared_openwam.manifest.v1"
# A session is named by the attempt's execution id (attempt id + ".r<nonce>"); LIBERO-Plus formal attempt ids reach
# 136 characters. 240 keeps the ledger's `<session>.jsonl` under the 255-byte file name limit.
SESSION_ID = re.compile(r"[A-Za-z0-9_.-]{1,240}")
# Control messages (ours; the session ports speak the official protocol).
LEASE, LEASE_ACK, RELEASE, RELEASE_ACK = "lease", "lease_ack", "release", "release_ack"
# A lease is held by an evaluation attempt or, in deployment, by a robot's kernel.
HOLDERS = ("attempt", "robot")
ERR_SESSIONS_FULL = "sessions_full"
ERR_SESSION_OPEN = "session_open"
ERR_ALREADY_LEASED = "already_leased"
ERR_BAD_REQUEST = "bad_request"
ERR_NOT_LEASED = "session_not_leased"
ERR_SESSION_CHANGED = "session_changed"
CONTROL_MAX_BYTES = 1024 * 1024
logger = logging.getLogger("oeh_eval.shared_openwam")


class EngineThread:
    """The one thread that runs every engine call. `run(fn)` queues `fn` (FIFO), blocks for its result, and returns
    it with the monotonic times it was queued, started and ended."""

    def __init__(self, name: str = "openwam-engine", clock: Callable[[], float] = time.monotonic):
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._clock = clock
        self.thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:  # a daemon thread: it ends with the process
            fn, box = self._jobs.get()
            box["started"] = self._clock()
            try:
                box["result"] = fn()
            except BaseException as exc:  # noqa: BLE001 - handed back to the caller's thread
                box["error"] = exc
            box["ended"] = self._clock()
            box["done"].set()

    def run(self, fn: Callable[[], Any]) -> tuple[Any, float, float, float]:
        if threading.current_thread() is self.thread:
            raise RuntimeError("an engine call from the engine thread itself would wait for itself")
        box: dict[str, Any] = {"queued": self._clock(), "done": threading.Event()}
        self._jobs.put((fn, box))
        box["done"].wait()
        if "error" in box:
            raise box["error"]
        return box["result"], box["queued"], box["started"], box["ended"]


class Ledger:
    """One JSON line per engine call, per session: `<dir>/<session>.jsonl`. Times are monotonic seconds."""

    def __init__(self, directory: Path | None):
        self.directory = directory
        self._lock = threading.Lock()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def write(self, session: str, record: dict) -> None:
        if self.directory is None:
            return
        line = json.dumps({"schema": CALL_SCHEMA, "session": session, **record}, sort_keys=True)
        with self._lock, open(self.directory / f"{session}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def event(self, kind: str, **payload) -> None:
        """Lease lifecycle in wall time, separate from inference-call ledgers."""
        if self.directory is None:
            return
        row = {"schema": "oeh.shared_openwam.lifecycle.v1", "kind": kind,
               "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "mono_s": time.monotonic(), "payload": payload}
        with self._lock, (self.directory / "_service-events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


class QueuedEngine:
    """The shared engine as one session sees it: `generate` and `generate_batch` run on the engine thread and are
    timed; every other attribute is the engine's own."""

    def __init__(self, engine: Any, worker: EngineThread, ledger: Ledger, session: str):
        self._engine, self._worker, self._ledger, self._session = engine, worker, ledger, session
        self._lock = threading.Lock()
        self.calls: list[dict] = []  # every call of the session
        self._pending: list[dict] = []  # calls since the last take()

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def _call(self, method: str, *args, **kwargs):
        bound = getattr(self._engine, method)
        return self.run(method, lambda: bound(*args, **kwargs))

    def run(self, method: str, fn: Callable[[], Any]):
        """`fn` (an engine call and whatever must follow it on the same thread) on the engine thread, timed."""
        result, queued, started, ended = self._worker.run(fn)
        with self._lock:
            record = {"call": len(self.calls) + 1, "method": method, "queued": queued, "started": started,
                      "ended": ended, "queue_ms": round((started - queued) * 1000, 3),
                      "gpu_ms": round((ended - started) * 1000, 3)}
            self.calls.append(record)
            self._pending.append(record)
        self._ledger.write(self._session, record)
        return result

    def generate(self, *args, **kwargs):
        return self._call("generate", *args, **kwargs)

    def generate_batch(self, *args, **kwargs):
        return self._call("generate_batch", *args, **kwargs)

    def take(self) -> list[dict]:
        """The calls made since the last take: the ones a reply is about to report."""
        with self._lock:
            pending, self._pending = self._pending, []
        return pending


def call_summary(calls: list[dict]) -> dict:
    queue_ms = sorted(c["queue_ms"] for c in calls)
    return {"generates": len(calls), "queue_ms_total": round(sum(queue_ms), 3),
            "gpu_ms_total": round(sum(c["gpu_ms"] for c in calls), 3),
            "queue_ms_max": queue_ms[-1] if queue_ms else 0.0}


class OfficialFlavor:
    """LIBERO, LIBERO-Plus/Pro and RoboTwin: one official `PolicyServer` per session over the shared engine, and the
    official handler's dispatch (openwam/deploy/server.py `ws_handler`) against it."""

    name = "official"

    def __init__(self, official: Any, wire: Any):
        self.official, self.wire = official, wire

    @property
    def engine(self) -> Any:
        return self.official.engine

    def new_server(self, engine: QueuedEngine) -> Any:
        server = type(self.official)(engine=engine, cfg=self.official.cfg)
        server._init_policy()
        return server

    def pong(self) -> dict:
        return {"type": self.wire.PONG, **self.official._ckpt_contract()}

    def error(self, code: str, message: str) -> dict:
        return {"type": self.wire.ERROR, "code": code, "message": message}

    def handle(self, server: Any, message: dict) -> dict:
        w = self.wire
        kind = message.get("type", w.OBS)
        try:
            if kind == w.RESET:
                server.reset()
                return {"type": w.RESET_ACK}
            if kind == w.OBS:
                result = server.predict(message)
                result["type"] = w.ACTION
                return result
            if kind == w.PING:
                return {"type": w.PONG, **server._ckpt_contract()}
            return self.error(w.ERR_UNKNOWN_TYPE, f"Unknown message type: {kind}")
        except w.ObsValidationError as exc:
            return self.error(w.ERR_OBS_VALIDATION, str(exc))
        except Exception as exc:  # noqa: BLE001 - the official handler answers every other failure the same way
            logger.exception("Error processing message")
            return self.error(w.ERR_INTERNAL, str(exc))

    def shutdown(self, server: Any) -> None:
        if hasattr(server, "shutdown"):
            server.shutdown()


class XPolicyLabWire:
    """The xpolicylab flavor's session protocol (ours): ping / reset / chunk, answered with pong / reset_ack /
    actions or error."""

    PING, PONG, RESET, RESET_ACK, OBS, ACTION, ERROR = "ping", "pong", "reset", "reset_ack", "chunk", "actions", "error"
    ERR_OBS_VALIDATION, ERR_INTERNAL, ERR_UNKNOWN_TYPE = "obs_validation_error", "internal_error", "unknown_message_type"
    MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class _Engine:
    """A session's engine (the xpolicylab flavor keeps no other per-session state: the client holds the stored
    observations, as the official adapter does)."""

    def __init__(self, engine: QueuedEngine):
        self.engine = engine


class XPolicyLabFlavor:
    """RoboDojo: XPolicyLab's official OpenWAM `Model`, loaded once, with its engine shared by the sessions.

    A `chunk` carries the payloads the client's own copy of the adapter encoded (`_encode_obs`); the session runs
    the rest of the adapter's `get_action_batch` up to the actions: `_conditions` (the official `ObsPreprocessor`),
    `engine.generate_batch` on the engine thread, the conversion to a host array and `_project_binary_dims`. The
    client cuts the chunk to `replan_steps` and converts it back to ee dicts, as in process. A `generate_batch` call
    takes each sample's seed from its conditions (default 42, deploy/engine.py:498), so its result does not depend
    on which session ran before it."""

    name = "xpolicylab"
    wire = XPolicyLabWire

    def __init__(self, model: Any):
        self.model = model
        if getattr(model, "_engine", None) is None:
            raise ValueError("the xpolicylab flavor needs a loaded Model (allow_dummy_policy loads none)")

    @property
    def engine(self) -> Any:
        return self.model._engine

    def new_server(self, engine: QueuedEngine) -> _Engine:
        return _Engine(engine)

    def pong(self) -> dict:
        return {"type": self.wire.PONG, "flavor": self.name, "inference_horizon": self.model.replan_steps,
                "rgb_encodings": ["raw", "png"]}

    def error(self, code: str, message: str) -> dict:
        return {"type": self.wire.ERROR, "code": code, "message": message}

    def chunk(self, server: _Engine, payloads: Any) -> dict:
        import numpy as np
        from oeh_policy.openwam_protocol import array_to_wire, payload_from_wire

        if not isinstance(payloads, list) or not payloads:
            raise ValueError("chunk needs a non-empty list of payloads")
        conditions = [self.model._conditions(payload_from_wire(p)) for p in payloads]
        engine = server.engine

        def generate():  # the copy to the host too, so gpu_ms includes the GPU sync and CUDA stays on one thread
            actions = engine._engine.generate_batch(conditions)["actions"]
            if hasattr(actions, "cpu"):
                actions = actions.detach().cpu().numpy()
            return np.asarray(actions)

        actions = self.model._wam_policy._project_binary_dims(engine.run("generate_batch", generate))
        return {"type": self.wire.ACTION, "actions": array_to_wire(actions)}

    def handle(self, server: _Engine, message: dict) -> dict:
        w = self.wire
        kind = message.get("type", w.OBS)
        try:
            if kind == w.OBS:
                return self.chunk(server, message.get("payloads"))
            if kind == w.RESET:
                return {"type": w.RESET_ACK}
            if kind == w.PING:
                return self.pong()
            return self.error(w.ERR_UNKNOWN_TYPE, f"Unknown message type: {kind}")
        except (KeyError, TypeError, ValueError) as exc:
            return self.error(w.ERR_OBS_VALIDATION, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - every other failure is answered, as the official handler does
            logger.exception("Error processing chunk")
            return self.error(w.ERR_INTERNAL, str(exc))

    def shutdown(self, server: _Engine) -> None:
        pass


class Refused(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Slot:
    def __init__(self, index: int):
        self.index, self.port, self.session = index, None, None


class Session:
    """One lease: an official server, the engine as it sees it, and the thread its messages run on."""

    def __init__(self, attempt: str, holder: str, slot: Slot, server: Any, engine: QueuedEngine, open_at_lease: int):
        self.attempt, self.holder, self.slot, self.server, self.engine = attempt, holder, slot, server, engine
        self.open_at_lease = open_at_lease
        self.leased_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.messages = 0
        self.connections: set = set()
        self.executor = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix=f"openwam-session-{slot.index}")

    def summary(self) -> dict:
        return {"session": self.attempt, "holder": self.holder, "port": self.slot.port, "messages": self.messages,
                "open_at_lease": self.open_at_lease, "leased_at": self.leased_at, **call_summary(self.engine.calls)}


def identity_sha256(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SharedServer:
    """The control port, the session ports and the engine thread around one flavor's engine."""

    def __init__(self, flavor: Any, max_sessions: int, ledger: Ledger, *, identity: dict | None = None):
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.flavor, self.max_sessions, self.ledger = flavor, max_sessions, ledger
        self.identity = {"schema": IDENTITY_SCHEMA, **(identity or {}), "flavor": flavor.name,
                         "max_sessions": max_sessions}
        self.identity_sha256 = identity_sha256(self.identity)
        self.service_id = uuid.uuid4().hex
        self.worker = EngineThread()
        self.slots = [Slot(i) for i in range(max_sessions)]
        self.sessions: dict[str, Session] = {}
        self.control_port: int | None = None
        self.warmup: dict | None = None
        self.ready = threading.Event()
        self._lock = threading.Lock()

    # -- sessions -------------------------------------------------------------------------------------------------

    def lease(self, attempt: Any, holder: Any = "attempt") -> Session:
        if not isinstance(attempt, str) or not SESSION_ID.fullmatch(attempt):
            raise Refused(ERR_BAD_REQUEST, f"lease needs an attempt id matching {SESSION_ID.pattern}")
        if holder not in HOLDERS:
            raise Refused(ERR_BAD_REQUEST, f"holder must be one of {HOLDERS}")
        with self._lock:
            if attempt in self.sessions:
                raise Refused(ERR_SESSION_OPEN, f"session {attempt} is already leased")
            free = next((slot for slot in self.slots if slot.session is None), None)
            if free is None:
                raise Refused(ERR_SESSIONS_FULL, f"shared OpenWAM service is full ({self.max_sessions} sessions)")
            engine = QueuedEngine(self.flavor.engine, self.worker, self.ledger, attempt)
            session = Session(attempt, holder, free, self.flavor.new_server(engine), engine, len(self.sessions))
            free.session = session
            self.sessions[attempt] = session
        logger.info("session %s leased on port %s (%d of %d)", attempt, free.port, len(self.sessions),
                    self.max_sessions)
        self.ledger.event("leased", session=attempt, port=free.port, open_sessions=len(self.sessions))
        return session

    async def release(self, session: Session, *, reason: str = "client_release") -> dict:
        with self._lock:
            if self.sessions.get(session.attempt) is not session:
                return session.summary()
            del self.sessions[session.attempt]
            session.slot.session = None
        self.ledger.event("releasing", session=session.attempt, reason=reason,
                          connections=len(session.connections))
        for websocket in list(session.connections):
            with contextlib.suppress(Exception):
                await websocket.close()
        # After the message in flight, if any: the server shuts down on its own thread, then the thread ends.
        done = session.executor.submit(self.flavor.shutdown, session.server)
        session.executor.shutdown(wait=False)
        with contextlib.suppress(Exception):
            await asyncio.wrap_future(done)
        logger.info("session %s released", session.attempt)
        self.ledger.event("released", session=session.attempt, reason=reason)
        return session.summary()

    def _run(self, session: Session, message: dict) -> dict:
        """On the session's thread: the official dispatch, then the engine time this message caused."""
        request_id = message.get("request_id")
        started = time.monotonic()
        self.ledger.event("dispatch_started", session=session.attempt, request_id=request_id)
        reply = self.flavor.handle(session.server, message)
        calls = session.engine.take()
        session.messages += 1
        if reply.get("type") == self.flavor.wire.ACTION:
            summary = call_summary(calls)
            reply.update(queue_ms=summary["queue_ms_total"], gpu_ms=summary["gpu_ms_total"], generated=bool(calls))
        self.ledger.event("dispatch_finished", session=session.attempt, request_id=request_id,
                          duration_ms=(time.monotonic()-started)*1000, **call_summary(calls))
        return reply

    def warm_up(self, message: dict) -> dict:
        """One recorded `obs` through a throwaway session before any lease, so compilation happens here, on the
        engine thread, and in no attempt."""
        engine = QueuedEngine(self.flavor.engine, self.worker, self.ledger, "warmup")
        server = self.flavor.new_server(engine)
        try:
            reply = self.flavor.handle(server, message)
        finally:
            self.flavor.shutdown(server)
        if reply.get("type") != self.flavor.wire.ACTION or not engine.calls:
            raise RuntimeError(f"warm-up did not produce an action: {reply.get('code')}: {reply.get('message')}")
        return call_summary(engine.calls)

    # -- wire -----------------------------------------------------------------------------------------------------

    def pong(self) -> dict:
        return {"type": "pong", "identity": self.identity, "identity_sha256": self.identity_sha256,
                "service_id": self.service_id, "sessions": {"open": len(self.sessions), "max": self.max_sessions,
                                                            "ports": [slot.port for slot in self.slots]}}

    def _control_error(self, code: str, message: str) -> dict:
        return {"type": "error", "code": code, "message": message}

    async def control(self, websocket) -> None:
        held: Session | None = None
        try:
            async for raw in websocket:
                try:
                    message = json.loads(raw)
                    if not isinstance(message, dict):
                        raise ValueError("not an object")
                except ValueError as exc:
                    await websocket.send(json.dumps(self._control_error(ERR_BAD_REQUEST, f"bad message: {exc}")))
                    continue
                kind = message.get("type")
                if kind == "ping":
                    reply = self.pong()
                elif kind == LEASE:
                    if held is not None:
                        reply = self._control_error(ERR_ALREADY_LEASED, f"this connection holds {held.attempt}")
                    else:
                        try:
                            held = self.lease(message.get("attempt"), message.get("holder", "attempt"))
                            reply = {"type": LEASE_ACK, "session": held.attempt, "port": held.slot.port,
                                     "identity_sha256": self.identity_sha256, "service_id": self.service_id,
                                     "open_sessions": len(self.sessions)}
                        except Refused as exc:
                            reply = self._control_error(exc.code, str(exc))
                elif kind == RELEASE:
                    if held is None:
                        reply = self._control_error(ERR_BAD_REQUEST, "this connection holds no lease")
                    else:
                        reply = {"type": RELEASE_ACK, **await self.release(held)}
                        held = None
                else:
                    reply = self._control_error("unknown_message_type", f"Unknown message type: {kind}")
                await websocket.send(json.dumps(reply))
        except Exception as exc:  # noqa: BLE001 - a dropped control connection ends its lease below
            logger.info("control connection ended: %s", type(exc).__name__)
            self.ledger.event("control_error", session=held.attempt if held else None,
                              error=type(exc).__name__, close_code=getattr(websocket, "close_code", None))
        finally:
            if held is not None:
                await self.release(held, reason="control_connection_ended")

    async def session_port(self, websocket, slot: Slot) -> None:
        """The official protocol on one session port. A connection serves the session that held the port at its
        first reset or obs; if that lease ends, the connection gets errors, never the next attempt's session."""
        flavor, bound = self.flavor, None
        try:
            async for raw in websocket:
                received = time.monotonic()
                try:
                    # Large RGB requests shouldn't block other sessions' control
                    # replies or deadlines on the service event loop.
                    message = await asyncio.to_thread(json.loads, raw)
                    if not isinstance(message, dict):
                        raise ValueError("request must be an object")
                except ValueError as exc:
                    await websocket.send(json.dumps(flavor.error(flavor.wire.ERR_INTERNAL, str(exc))))
                    continue
                request_id = message.get("request_id")
                self.ledger.event("request_received", session=slot.session.attempt if slot.session else None,
                                  port=slot.port, request_id=request_id,
                                  request_bytes=len(raw.encode("utf-8") if isinstance(raw, str) else raw),
                                  decode_ms=(time.monotonic()-received)*1000,
                                  message_type=message.get("type"))
                if message.get("type", flavor.wire.OBS) == flavor.wire.PING:
                    reply = flavor.pong()
                elif (session := slot.session) is None:
                    reply = flavor.error(ERR_NOT_LEASED, f"no session is leased on port {slot.port}")
                elif bound is not None and session is not bound:
                    reply = flavor.error(ERR_SESSION_CHANGED, "the session this connection served has ended")
                else:
                    bound = session
                    session.connections.add(websocket)
                    try:
                        reply = await asyncio.wrap_future(session.executor.submit(self._run, session, message))
                    except RuntimeError:  # released while this message waited
                        reply = flavor.error(ERR_SESSION_CHANGED, f"session {session.attempt} was released")
                if request_id is not None:
                    reply["request_id"] = request_id
                encoding = time.monotonic()
                encoded = await asyncio.to_thread(json.dumps, reply)
                self.ledger.event("reply_ready", session=bound.attempt if bound else None,
                                  port=slot.port, request_id=request_id,
                                  encode_ms=(time.monotonic()-encoding)*1000,
                                  reply_bytes=len(encoded.encode("utf-8")))
                sent = time.monotonic()
                await websocket.send(encoded)
                self.ledger.event("reply_sent", session=bound.attempt if bound else None,
                                  port=slot.port, request_id=request_id,
                                  send_ms=(time.monotonic()-sent)*1000)
        except Exception as exc:  # noqa: BLE001 - a dropped connection leaves its session to the lease holder
            logger.info("session port %s connection ended: %s", slot.port, type(exc).__name__)
            self.ledger.event("session_error", session=bound.attempt if bound else None,
                              port=slot.port, error=type(exc).__name__,
                              close_code=getattr(websocket, "close_code", None))
        finally:
            if bound is not None:
                bound.connections.discard(websocket)

    def manifest(self, host: str) -> dict:
        return {"schema": MANIFEST_SCHEMA, "identity": self.identity, "identity_sha256": self.identity_sha256,
                "service": {"service_id": self.service_id, "pid": os.getpid(), "host": host,
                            "control_port": self.control_port, "session_ports": [slot.port for slot in self.slots],
                            "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                            "warmup": self.warmup}}

    async def serve(self, host: str, port: int, stop: asyncio.Event | None = None, *,
                    session_ports: list[int] | None = None, manifest: Path | None = None,
                    warmup: dict | None = None, advertise: str | None = None) -> None:
        """Warm up, open the control port and the session ports (port 0: any free one), write the manifest, and
        serve until `stop`. Session ports default to port+1 .. port+N. `advertise`: the host name the manifest
        gives clients on other hosts (remote serving binds 0.0.0.0)."""
        import websockets

        stop = stop or asyncio.Event()
        if session_ports is None:
            session_ports = [port + 1 + i if port else 0 for i in range(self.max_sessions)]
        if len(session_ports) != self.max_sessions:
            raise ValueError("one session port per session")
        if warmup is not None:
            self.warmup = await asyncio.to_thread(self.warm_up, warmup)
        try:
            async with contextlib.AsyncExitStack() as stack:
                server = await stack.enter_async_context(
                    websockets.serve(self.control, host, port, max_size=CONTROL_MAX_BYTES, ping_interval=None))
                self.control_port = server.sockets[0].getsockname()[1]
                for slot, wanted in zip(self.slots, session_ports):
                    server = await stack.enter_async_context(websockets.serve(
                        lambda ws, slot=slot: self.session_port(ws, slot), host, wanted,
                        max_size=self.flavor.wire.MAX_MESSAGE_BYTES, ping_interval=None))
                    slot.port = server.sockets[0].getsockname()[1]
                if manifest is not None:
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    partial = manifest.with_suffix(manifest.suffix + ".partial")
                    partial.write_text(json.dumps(self.manifest(advertise or host), indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
                    partial.replace(manifest)
                logger.info("shared OpenWAM service %s: control ws://%s:%d, sessions on %s", self.service_id, host,
                            self.control_port, [slot.port for slot in self.slots])
                self.ready.set()
                await stop.wait()
                for session in list(self.sessions.values()):
                    await self.release(session)
        finally:
            self.ready.clear()
            if manifest is not None:
                with contextlib.suppress(FileNotFoundError):
                    manifest.unlink()


def gpu_identity(index: int | None) -> dict:
    """The GPU this service computes on, as nvidia-smi lists it (index: the physical GPU the pod step assigned)."""
    if index is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        index = int(visible) if visible.isdigit() else None
    if index is None:
        return {"error": "GPU index unknown: pass --gpu or a single CUDA_VISIBLE_DEVICES"}
    from .compute import live_gpu

    live = live_gpu()
    if "error" in live:
        return {"index": index, "error": live["error"]}
    if index >= len(live["gpus"]):
        return {"index": index, "error": f"nvidia-smi lists {len(live['gpus'])} GPUs"}
    return {"index": index, **live["gpus"][index]}


def serve_until_stopped(shared: SharedServer, host: str, port: int, *, manifest: Path | None = None,
                        warmup: dict | None = None, advertise: str | None = None) -> None:
    """Serve until SIGTERM / SIGINT, which release every session and remove the manifest before the process ends."""
    async def until_stopped():
        stop, loop = asyncio.Event(), asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await shared.serve(host, port, stop, manifest=manifest, warmup=warmup, advertise=advertise)

    asyncio.run(until_stopped())


XPOLICYLAB_MODEL = "XPolicyLab.policy.OpenWAM.model"
XPOLICYLAB_PATH_KEYS = ("ckpt_dir", "openwam_root", "openwam_deploy_config")


def xpolicylab_view(model_cfg: dict, module: Any) -> dict:
    """What the xpolicylab flavor's engine was built from, in the terms a RoboDojo campaign freezes: the adapter
    source, the checkpoint, OpenWAM source and deploy config paths (resolved) and the deploy config's content."""
    from .record import sha_file

    view = {key: str(Path(str(model_cfg[key])).expanduser().resolve()) for key in XPOLICYLAB_PATH_KEYS}
    view.update(model_module=module.__name__, model_sha256=sha_file(Path(module.__file__)),
                deploy_config_sha256=sha_file(Path(view["openwam_deploy_config"])),
                device=str(model_cfg.get("device") or "cuda"), env_cfg_type=model_cfg.get("env_cfg_type"),
                action_type=model_cfg.get("action_type") or "ee")
    return view


def build_xpolicylab(model_cfg: dict, max_sessions: int, ledger: Ledger, *, identity: dict | None = None,
                     model_module: str = XPOLICYLAB_MODEL) -> SharedServer:
    """Load XPolicyLab's official OpenWAM Model once (its own constructor: the correctness-first overrides, the
    checkpoint, the preprocessor) and share its engine. `replan_steps` is left to the engine's inference horizon,
    which the pong reports; each client applies its own model_cfg's value first, as the adapter does in process."""
    import importlib

    for key in XPOLICYLAB_PATH_KEYS:
        if not model_cfg.get(key):
            raise ValueError(f"the xpolicylab flavor needs an explicit {key}")
    module = importlib.import_module(model_module)
    cfg = {**model_cfg, "replan_steps": None, "allow_dummy_policy": False}
    model = module.Model(cfg)
    recorded = {**(identity or {}), "xpolicylab_view": xpolicylab_view(cfg, module)}
    return SharedServer(XPolicyLabFlavor(model), max_sessions, ledger, identity=recorded)


def install(module: Any, max_sessions: int, ledger: Ledger, *, argv: list[str] | None = None,
            identity: dict | None = None, manifest: Path | None = None, warmup: dict | None = None,
            advertise: str | None = None) -> None:
    """Make the official `main` serve sessions: its `build_server_from_config` still builds (and loads) the engine
    once, then the built server's `run` is the shared service instead of the single-connection loop. With `argv`
    (the official arguments), the identity records what the build received, as `runtime_config.server_view` does
    for the single-tenant server, without the host and port."""
    from . import runtime_config

    parsed = vars(module._build_argparser().parse_args(argv)) if argv is not None else None
    original = module.build_server_from_config

    def build(cfg: Any, ckpt_dir: Any, device: Any = "cuda", ckpt_name: Any = None) -> Any:
        recorded = dict(identity or {})
        if parsed is not None:
            view = runtime_config.server_view(parsed, cfg, ckpt_dir=ckpt_dir, device=device, ckpt_name=ckpt_name)
            recorded["server_view"] = {k: v for k, v in view.items() if k not in ("host", "port")}
        official = original(cfg=cfg, ckpt_dir=ckpt_dir, device=device, ckpt_name=ckpt_name)
        shared = SharedServer(OfficialFlavor(official, module), max_sessions, ledger, identity=recorded)

        def run(host="0.0.0.0", port=8848):
            serve_until_stopped(shared, host, port, manifest=manifest, warmup=warmup, advertise=advertise)

        official.run = run
        official.shared = shared
        return official

    module.build_server_from_config = build


def main(argv: list[str] | None = None) -> None:
    from .libero_official import split_argv
    from .libero_openwam import import_official_server
    from .record import sha_file

    argv = list(sys.argv[1:] if argv is None else argv)
    # The xpolicylab flavor has no official server arguments, and serving.py adds `--` only when there are some.
    own, official = split_argv(argv) if "--" in argv else (argv, [])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flavor", choices=("official", "xpolicylab"), default="official")
    parser.add_argument("--openwam-root", type=Path, help="official flavor: the OpenWAM source root")
    parser.add_argument("--server-sha256", help="refuse to start unless openwam/deploy/server.py has this sha256")
    parser.add_argument("--model-cfg", help="xpolicylab flavor: the model_cfg (a JSON object) the official "
                                            "XPolicyLab Model is built with")
    parser.add_argument("--model-module", default=XPOLICYLAB_MODEL, help="xpolicylab flavor: the Model's module")
    parser.add_argument("--host", default="127.0.0.1", help="xpolicylab flavor: the address to serve on")
    parser.add_argument("--advertise", help="the host name the manifest gives clients (remote serving: this pod's "
                                            "private-network name; the default is the address served on)")
    parser.add_argument("--port", type=int, help="xpolicylab flavor: the control port P (sessions P+1 .. P+N)")
    parser.add_argument("--max-sessions", type=int, required=True)
    parser.add_argument("--ledger", type=Path, help="directory for the per-session call ledgers")
    parser.add_argument("--manifest", type=Path, help="where to write the service's identity and ports once ready")
    parser.add_argument("--warmup-obs", type=Path,
                        help="a session message (JSON: official obs, or xpolicylab chunk) to run once before serving")
    parser.add_argument("--gpu", type=int, help="the physical GPU index this service runs on (for its identity)")
    args = parser.parse_args(own)
    warmup = json.loads(args.warmup_obs.read_text(encoding="utf-8")) if args.warmup_obs else None
    identity = {"gpu": gpu_identity(args.gpu), "warmup_sha256": sha_file(args.warmup_obs) if args.warmup_obs else None}
    if args.flavor == "xpolicylab":
        if args.model_cfg is None or args.port is None or official:
            parser.error("the xpolicylab flavor takes --model-cfg and --port, and no official arguments")
        model_cfg = json.loads(args.model_cfg)
        shared = build_xpolicylab(model_cfg, args.max_sessions, Ledger(args.ledger), identity=identity,
                                  model_module=args.model_module)
        serve_until_stopped(shared, args.host, args.port, manifest=args.manifest, warmup=warmup,
                            advertise=args.advertise)
        return
    if args.openwam_root is None:
        parser.error("the official flavor needs --openwam-root")
    module = import_official_server(args.openwam_root, args.server_sha256)
    identity.update(openwam_root=str(args.openwam_root.resolve()), server_sha256=sha_file(Path(module.__file__)))
    install(module, args.max_sessions, Ledger(args.ledger), argv=official, identity=identity,
            manifest=args.manifest, warmup=warmup, advertise=args.advertise)
    module.main(official)


if __name__ == "__main__":
    main()
