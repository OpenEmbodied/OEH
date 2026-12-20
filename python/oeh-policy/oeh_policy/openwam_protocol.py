"""OpenWAM in a session of a shared service (oeh_eval.shared_openwam), as the code that called it in process sees it.

Two flavors, one per way OpenWAM is evaluated.

The official server's methods, over its WebSocket protocol (LIBERO family, RoboTwin):

`OfficialModelBoundary` (libero_boundary) calls `reset` and `predict` on the official `PolicyServer` it was given, and
`LiberoService.ping` reads its `_ckpt_contract()`. With shared OpenWAM serving (oeh_eval.shared_openwam) the official
server lives in the GPU's service process, in a session leased for this attempt; this client gives the boundary the
same three methods over one persistent connection to that session:

- `reset()` sends `reset` and expects `reset_ack`;
- `predict(obs)` sends one `obs` and returns the reply's mapping (`action`, `step`, `latency_ms`, and the service's
  `queue_ms`, `gpu_ms`, `generated`). It is sent once: a dropped connection fails the call, as an ambiguous request
  is never retried on the OEH side (the official client resends; that is the direct condition's behaviour);
- `_ckpt_contract()` pings the session and returns the pong's contract fields.

JSON does not change an action: the official server sends `action.tolist()`, and a float32 survives the round trip
through a Python float. `take_timing()` returns the service time of the calls since the previous take, for the
runtime's model_timing events.

XPolicyLab's OpenWAM Model with its engine in the service (RoboDojo): `remote_xpolicylab_model(Model)` subclasses the
official XPolicyLab adapter, so encoding the observation (world -> robot base -> EEF20), the action decoding back to
ee dicts and the replan cut stay the official code, in this process. Only what touched the weights moves: the
service runs the adapter's `_conditions` (the official `ObsPreprocessor`), `engine.generate_batch` and
`_project_binary_dims` with the Model it loaded once, and returns the actions. RGB images use lossless PNG when smaller than raw bytes;
legacy dtype/shape arrays remain accepted. No input pixels or action values change.
"""
from __future__ import annotations

import atexit
import base64
import datetime
import io
import json
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any, Mapping

MAX_MESSAGE_BYTES = 32 * 1024 * 1024  # the official server's cap
XPOLICYLAB_MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # three raw camera frames per request, base64
# Where an attempt's launcher puts its leased session for the policy server it starts (RoboDojo; before 2026-11-03).
SESSION_ENV = "OEH_OPENWAM_SESSION"
# Lease held by the policy process itself (2026-11-03, plan B): the launcher names the service manifest (a file, or a
# pool's directory of instance manifests) and the attempt id; the process leases a session, keeps the control
# connection for its lifetime (the service releases the session when it closes), and re-leases after a transport
# failure (`RemoteModel.recover_session`).
MANIFEST_ENV = "OEH_OPENWAM_MANIFEST"
ATTEMPT_ENV = "OEH_OPENWAM_ATTEMPT"
SESSION_FILE = "openwam-session.json"  # the attempt's session record, as oeh_eval.serving reads it
SESSION_SCHEMA = "oeh.eval.openwam_session.v1"
MANIFEST_SCHEMA = "oeh.shared_openwam.manifest.v1"
LEASE_TIMEOUT_S = 10.0
# The service's codes that say the session this client held is gone (oeh_eval.shared_openwam).
SESSION_GONE_CODES = ("session_not_leased", "session_changed")


class ProtocolError(RuntimeError):
    pass


class SharedTransportError(ProtocolError):
    """A shared inference connection failed; the request is never replayed."""


def websockets_connect(**fixed):
    """websockets' sync `connect`, given only the options this version names (the pods carry 12.0 to 16.x).

    Before 15 there is no `ping_interval` or `proxy`, and an unknown option reaches socket.create_connection (13.x)
    or raises at once (12.0). From 15 on, `proxy` defaults to HTTP(S)_PROXY / ALL_PROXY, 127.0.0.1 included unless
    no_proxy names it, so it is turned off. `fixed` overrides what the caller passes."""
    import inspect

    from websockets.sync.client import connect

    named = {name for name, p in inspect.signature(connect).parameters.items() if p.kind is p.KEYWORD_ONLY}

    def filtered(url: str, **options):
        options = {"proxy": None, **options, **fixed}
        return connect(url, **{k: v for k, v in options.items() if k in named})

    return filtered


class ProtocolPolicyClient:
    def __init__(self, address: str, *, timeout: float = 600.0, connect=None):
        connect = connect or websockets_connect()
        self.address, self.timeout = address, timeout
        self._connect = connect
        self._connection = connect(address, max_size=MAX_MESSAGE_BYTES, open_timeout=30, ping_interval=None,
                                   close_timeout=10).__enter__()
        self._lock = threading.Lock()
        self._transport_records = []
        self._timing = {"calls": 0, "generates": 0, "queue_ms": 0.0, "gpu_ms": 0.0}

    def reconnect(self, address: str | None = None) -> None:
        """A fresh connection to ``address`` (default the current one) in place of the dropped one. Nothing in flight
        is replayed: the caller resends its request on the new connection."""
        with self._lock:
            try:
                self._connection.close()
            except Exception:  # noqa: BLE001 - the old connection is already gone
                pass
            self.address = address or self.address
            try:
                self._connection = self._connect(self.address, max_size=MAX_MESSAGE_BYTES, open_timeout=30,
                                                 ping_interval=None, close_timeout=10).__enter__()
            except Exception as exc:  # noqa: BLE001 - connect errors of websockets/socket
                raise SharedTransportError(f"shared OpenWAM reconnect to {self.address} failed: "
                                           f"{type(exc).__name__}") from exc

    def _ask(self, message: Mapping[str, Any]) -> dict:
        from websockets.exceptions import ConnectionClosed
        message = {"request_id": uuid.uuid4().hex, **message}
        record = {"request_id": message["request_id"], "type": message.get("type"),
                  "stage": "serialize", "started_utc": time.time()}
        if "client_encode_ms" in message:
            record["encode_ms"] = message["client_encode_ms"]
        start = time.monotonic()
        try:
            with self._lock:
                try:
                    raw = json.dumps(message, separators=(",", ":"))
                    record.update(serialize_ms=(time.monotonic()-start)*1000,
                                  request_bytes=len(raw.encode("utf-8")), stage="send")
                    sent = time.monotonic()
                    self._connection.send(raw)
                    record.update(send_ms=(time.monotonic()-sent)*1000, stage="receive")
                    received = time.monotonic()
                    answer = self._connection.recv(timeout=self.timeout)
                    record.update(receive_ms=(time.monotonic()-received)*1000,
                                  reply_bytes=len(answer.encode("utf-8") if isinstance(answer, str) else answer),
                                  stage="decode")
                    reply = json.loads(answer)
                    record["stage"] = "completed"
                except BaseException as exc:
                    record["error"] = type(exc).__name__
                    raise
                finally:
                    record["elapsed_ms"] = (time.monotonic()-start)*1000
                    # Keep failed send/recv evidence under the same lock as timing;
                    # abort_request releases a stuck socket before timing is drained.
                    if not hasattr(self, "_transport_records"):
                        self._transport_records = []
                    self._transport_records.append(record)
                    self._transport_records = self._transport_records[-64:]
        except (OSError, TimeoutError, ConnectionClosed) as exc:
            raise SharedTransportError(f"shared OpenWAM {message.get('type')} transport failed: "
                                       f"{type(exc).__name__}") from exc
        if not isinstance(reply, dict):
            raise ProtocolError("shared OpenWAM session replied with no object")
        if reply.get("request_id", message["request_id"]) != message["request_id"]:
            raise ProtocolError("shared OpenWAM response request id differs")
        reply.pop("request_id", None)  # transport metadata isn't a model contract field
        if reply.get("type") == "error":
            raise ProtocolError(f"shared OpenWAM session: {reply.get('code')}: {reply.get('message')}")
        return reply

    def set_request_timeout(self, seconds: float) -> None:
        import math
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("shared inference timeout must be finite and positive")
        self.timeout = float(seconds)

    def abort_request(self) -> None:
        """Unblock a send/receive without acquiring the request's held lock."""
        import socket
        try:
            self._connection.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # already disconnected

    def reset(self) -> None:
        reply = self._ask({"type": "reset"})
        if reply.get("type") != "reset_ack":
            raise ProtocolError(f"reset answered with {reply.get('type')!r}")

    def predict(self, obs: Mapping[str, Any]) -> dict:
        reply = self._ask({**obs, "type": "obs"})
        if reply.get("type") != "action":
            raise ProtocolError(f"obs answered with {reply.get('type')!r}")
        with self._lock:
            self._timing["calls"] += 1
            self._timing["generates"] += bool(reply.get("generated"))
            self._timing["queue_ms"] += float(reply.get("queue_ms") or 0.0)
            self._timing["gpu_ms"] += float(reply.get("gpu_ms") or 0.0)
        return {key: value for key, value in reply.items() if key != "type"}

    def _ckpt_contract(self) -> dict:
        reply = self._ask({"type": "ping"})
        if reply.get("type") != "pong":
            raise ProtocolError(f"ping answered with {reply.get('type')!r}")
        return {key: value for key, value in reply.items() if key != "type"}

    def take_timing(self) -> dict:
        """Service time of the predicts since the last take: calls, generates, queue_ms, gpu_ms."""
        with self._lock:
            taken = dict(self._timing, queue_ms=round(self._timing["queue_ms"], 3),
                         gpu_ms=round(self._timing["gpu_ms"], 3),
                         transport=getattr(self, "_transport_records", []))
            self._transport_records = []
            self._timing = {"calls": 0, "generates": 0, "queue_ms": 0.0, "gpu_ms": 0.0}
        return taken

    def shutdown(self) -> None:
        try:
            self._connection.close()
        except Exception:  # noqa: BLE001 - closing a dropped connection
            pass


# -- the session lease, held by this process -----------------------------------------------------------------------

def _control_connect(url: str, timeout: float):
    return websockets_connect()(url, max_size=None, open_timeout=timeout, close_timeout=timeout,
                                ping_interval=None)


def read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no shared OpenWAM service: {path} does not exist (start it first)") from None
    except (OSError, ValueError) as exc:
        raise ValueError(f"shared OpenWAM manifest {path} unreadable: {exc}") from None
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path} is not a {MANIFEST_SCHEMA} manifest")
    return manifest


def control_url(manifest: Mapping[str, Any]) -> str:
    service = manifest["service"]
    host = service.get("host") or "127.0.0.1"
    return f"ws://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{service['control_port']}"


class SessionLease:
    """One session of a shared OpenWAM service for one attempt, leased and held by the policy process (plan B,
    2026-11-03). ``manifest`` is one instance's manifest or a pool's directory of them; ``acquire`` leases from the
    least loaded instance that answers, ``recover`` re-leases after the control connection dropped (the service
    released the session then): the instance it held first, else the pool. The control connection stays open for
    the process's lifetime, so a process that dies releases its session by itself; ``release`` at exit reports the
    service's summary into the attempt's ``openwam-session.json`` (the record oeh_eval.serving.summary reads)."""

    def __init__(self, manifest: Path, attempt: str, *, timeout: float = LEASE_TIMEOUT_S,
                 record_dir: Path | None = None, connect=None):
        self.manifest_path, self.attempt, self.timeout = Path(manifest), attempt, timeout
        self.record_dir = Path(record_dir) if record_dir else None
        self._connect = connect or _control_connect
        self.manifest: dict | None = None
        self.leased_manifest: Path | None = None
        self.ack: dict | None = None
        self.released: dict | None = None
        self.release_error: str | None = None
        self.error: str | None = None
        self.tried: list[dict] = []
        self.recoveries: list[dict] = []
        self.started_at = self.ended_at = None
        self._connection = None
        self._lock = threading.Lock()
        self._leases = 0

    # -- manifests ------------------------------------------------------------------------------------------------

    def manifests(self) -> list[Path]:
        if self.manifest_path.suffix != ".json":
            found = sorted(p for p in self.manifest_path.glob("*.json") if p.is_file())
            if not found:
                raise ValueError(f"no shared OpenWAM service in pool {self.manifest_path.name}: "
                                 f"{self.manifest_path} has no manifest")
            return found
        return [self.manifest_path]

    def ping(self, manifest: Mapping[str, Any]) -> dict:
        with self._connect(control_url(manifest), self.timeout) as connection:
            connection.send(json.dumps({"type": "ping"}))
            return json.loads(connection.recv(timeout=self.timeout))

    @property
    def host(self) -> str:
        return control_url(self.manifest).split("://", 1)[1].rsplit(":", 1)[0]

    @property
    def port(self) -> int:
        return int(self.ack["port"])

    @property
    def address(self) -> str:
        return f"ws://{self.host}:{self.port}"

    # -- lease ----------------------------------------------------------------------------------------------------

    def acquire(self, prefer: Path | None = None) -> "SessionLease":
        """Lease from ``prefer`` first, else from the least loaded instance that answers, then the next ones."""
        paths = self.manifests()
        ordered: list[Path] = []
        if prefer is not None and prefer in paths:
            ordered.append(prefer)
        loads = []
        for path in paths:
            if path in ordered:
                continue
            if len(paths) == 1:
                loads.append((0.0, str(path), path))
                continue
            try:
                sessions = self.ping(read_manifest(path)).get("sessions") or {}
                loads.append((sessions.get("open", 0) / max(1, sessions.get("max") or 1), str(path), path))
            except Exception as exc:  # noqa: BLE001 - a dead instance is skipped, the others may still serve
                self.tried.append({"manifest": str(path), "error": f"{type(exc).__name__}: {exc}"})
        ordered += [path for _, _, path in sorted(loads)]
        for path in ordered:
            try:
                return self._acquire(path)
            except Exception as exc:  # noqa: BLE001 - full, gone or restarted: the next instance
                self.tried.append({"manifest": str(path), "error": f"{type(exc).__name__}: {exc}"})
        raise RuntimeError(f"no instance leased a session for {self.attempt}: "
                           + "; ".join(f"{Path(t['manifest']).name}: {t['error']}" for t in self.tried[-len(ordered):]))

    def _acquire(self, path: Path) -> "SessionLease":
        manifest = read_manifest(path)
        connection = self._connect(control_url(manifest), self.timeout).__enter__()
        try:
            session = self.attempt
            for retry in range(3):
                connection.send(json.dumps({"type": "lease", "attempt": session}))
                ack = json.loads(connection.recv(timeout=self.timeout))
                if ack.get("type") == "lease_ack":
                    break
                if ack.get("code") == "session_open" and retry < 2:
                    # The service has not yet noticed that the old control connection died (a half-open tunnel):
                    # the same attempt under a fresh session name.
                    session = f"{self.attempt}.k{self._leases + 1}"
                    continue
                raise RuntimeError(f"shared OpenWAM service refused the lease: {ack.get('code')}: {ack.get('message')}")
            if ack.get("identity_sha256") != manifest.get("identity_sha256") or \
                    ack.get("service_id") != manifest["service"].get("service_id"):
                raise RuntimeError("the shared OpenWAM service that leased is not the one its manifest describes")
        except BaseException:
            connection.close()
            raise
        with self._lock:
            self._drop_connection()
            self._connection, self.manifest, self.leased_manifest, self.ack = connection, manifest, path, ack
            self._leases += 1
            if self.started_at is None:
                self.started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                atexit.register(self.release)
        return self

    def _drop_connection(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:  # noqa: BLE001
                pass
            self._connection = None

    def recover(self) -> dict:
        """After the control connection (and with it the session) was lost: lease again, the same instance first."""
        previous = {"manifest": str(self.leased_manifest), "session": (self.ack or {}).get("session"),
                    "port": (self.ack or {}).get("port")}
        with self._lock:
            self._drop_connection()
        self.acquire(prefer=self.leased_manifest)
        entry = {"at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "from": previous,
                 "to": {"manifest": str(self.leased_manifest), "session": self.ack.get("session"),
                        "port": self.ack.get("port"), "service_id": self.ack.get("service_id")},
                 "same_instance": str(self.leased_manifest) == previous["manifest"]}
        self.recoveries.append(entry)
        self.write_record()
        return entry

    def release(self) -> None:
        with self._lock:
            connection, self._connection = self._connection, None
        if connection is None:
            return
        try:
            connection.send(json.dumps({"type": "release"}))
            reply = json.loads(connection.recv(timeout=self.timeout))
            if reply.get("type") == "release_ack":
                self.released = reply
            else:
                self.release_error = f"{reply.get('code')}: {reply.get('message')}"
        except Exception as exc:  # noqa: BLE001 - the session is freed when the connection closes anyway
            self.release_error = f"{type(exc).__name__}: {exc}"
        finally:
            self.ended_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            try:
                connection.close()
            except Exception:  # noqa: BLE001
                pass
            self.write_record()

    # -- record ---------------------------------------------------------------------------------------------------

    @property
    def record(self) -> dict:
        manifest = self.manifest or {}
        return {"schema": SESSION_SCHEMA, "mode": "shared", "holder": "policy_process",
                "manifest": str(self.leased_manifest or self.manifest_path), "tried": self.tried,
                "identity": manifest.get("identity"), "identity_sha256": manifest.get("identity_sha256"),
                "service": manifest.get("service"), "lease": self.ack, "release": self.released,
                "release_error": self.release_error, "error": self.error, "recoveries": self.recoveries,
                "started_at": self.started_at, "ended_at": self.ended_at}

    def write_record(self, error: str | None = None) -> Path | None:
        if error is not None:
            self.error = error
        if self.record_dir is None:
            return None
        path = self.record_dir / SESSION_FILE
        try:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self.record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except OSError:
            return None
        return path


def record_dir_from_env() -> Path | None:
    """Where the attempt's records go: next to the policy event sidecar (OEH_EVAL_EVENTS)."""
    events = os.environ.get("OEH_EVAL_EVENTS")
    return Path(events).parent if events else None


# -- XPolicyLab (RoboDojo) ----------------------------------------------------------------------------------------

def array_to_wire(value: Any) -> dict:
    """An array as dtype, shape and its raw bytes: exact for every dtype, unlike a JSON list of floats."""
    import numpy as np

    array = np.ascontiguousarray(value)
    return {"dtype": array.dtype.str, "shape": list(array.shape), "data": base64.b64encode(array.tobytes()).decode()}


def array_from_wire(value: Mapping[str, Any]) -> Any:
    import numpy as np

    array = np.frombuffer(base64.b64decode(value["data"]), dtype=np.dtype(value["dtype"]))
    return array.reshape([int(n) for n in value["shape"]]).copy()


def payload_to_wire(payload: Mapping[str, Any], *, lossless: bool = True) -> dict:
    """The adapter's RGB images, prompt and EEF20 state, with lossless image compression."""
    import numpy as np
    from PIL import Image

    images = {}
    for name, image in payload["images"].items():
        mode = getattr(image, "mode", "RGB")
        if mode != "RGB":
            raise ValueError(f"camera {name}: expected an RGB image, got mode {mode}")
        array = np.asarray(image, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(f"camera {name}: expected HxWx3 RGB")
        if not lossless:
            images[name] = array_to_wire(array)
            continue
        buf = io.BytesIO()
        # PNG is lossless: no resize, color conversion, or changed model pixels.
        Image.fromarray(array).save(buf, format="PNG", compress_level=1)
        encoded = buf.getvalue()
        images[name] = ({"encoding": "png", "shape": list(array.shape),
                         "data": base64.b64encode(encoded).decode()}
                        if len(encoded) < array.nbytes else array_to_wire(array))
    return {"images": images, "prompt": payload["prompt"], "state": payload["state"]}


def payload_from_wire(wire: Mapping[str, Any]) -> dict:
    from PIL import Image

    images = {}
    for name, value in wire["images"].items():
        if value.get("encoding") == "png":
            shape = value["shape"]
            if (len(shape) != 3 or shape[2] != 3 or min(shape) <= 0
                    or shape[0]*shape[1]*3 > XPOLICYLAB_MAX_MESSAGE_BYTES):
                raise ValueError("invalid RGB image shape")
            with Image.open(io.BytesIO(base64.b64decode(value["data"], validate=True))) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.size != (shape[1], shape[0]):
                    raise ValueError("PNG image differs from declared RGB shape")
                images[name] = image.copy()
        elif "encoding" in value:
            raise ValueError("unknown image encoding")
        else:
            images[name] = Image.fromarray(array_from_wire(value), mode="RGB")
    return {"images": images, "prompt": wire["prompt"], "state": wire["state"]}


class XPolicyLabSessionClient(ProtocolPolicyClient):
    """The shared engine as the XPolicyLab adapter calls it: `generate_batch(payloads)` -> {"actions": (B, T, D)}.

    The service has already applied `_project_binary_dims`; the returned actions are what the in-process adapter
    holds after that line."""

    def __init__(self, address: str, *, timeout: float = 600.0, connect=None):
        super().__init__(address, timeout=timeout,
                         connect=connect or websockets_connect(max_size=XPOLICYLAB_MAX_MESSAGE_BYTES))
        self._image_encodings = None

    def _ckpt_contract(self) -> dict:
        contract = super()._ckpt_contract()
        self._image_encodings = contract.get("rgb_encodings", ["raw"])
        return contract

    def generate_batch(self, payloads: list) -> dict:
        if self._image_encodings is None:
            self._ckpt_contract()
        started = time.monotonic()
        encoded = [payload_to_wire(p, lossless="png" in self._image_encodings) for p in payloads]
        reply = self._ask({"type": "chunk", "payloads": encoded,
                           "client_encode_ms": (time.monotonic()-started)*1000})
        if reply.get("type") != "actions":
            raise ProtocolError(f"chunk answered with {reply.get('type')!r}")
        with self._lock:
            self._timing["calls"] += 1
            self._timing["generates"] += bool(reply.get("generated"))
            self._timing["queue_ms"] += float(reply.get("queue_ms") or 0.0)
            self._timing["gpu_ms"] += float(reply.get("gpu_ms") or 0.0)
        return {"actions": array_from_wire(reply["actions"]), "video": None}


class _ProjectedByService:
    """Stands in for the adapter's `_wam_policy`: the service applied the projection before replying."""

    @staticmethod
    def _project_binary_dims(actions):
        return actions


def remote_xpolicylab_model(official_model: type) -> type:
    """A subclass of XPolicyLab's official OpenWAM `Model` whose engine is a shared service session.

    It is constructed with the launcher's model_cfg and the session address. The official constructor runs with
    `allow_dummy_policy` set, which validates the robot and action type, resolves the OpenWAM source root and loads
    the calibration but loads no checkpoint (its "checkpoint loading skipped" line says only that); the instance then
    serves real actions. `replan_steps` resolves as in process: the model_cfg's value, else the engine's inference
    horizon, which the session's pong reports.
    """

    class RemoteModel(official_model):
        def __init__(self, model_cfg, address: str | None = None, *, lease: "SessionLease | None" = None):
            cfg = dict(model_cfg)
            if str(cfg.get("allow_dummy_policy", False)).strip().lower() in {"1", "true", "yes", "y", "on"}:
                raise ValueError("dummy policy cannot run on a shared OpenWAM session")
            if (address is None) == (lease is None):
                raise ValueError("a shared OpenWAM session is an address or a lease held by this process")
            super().__init__({**cfg, "allow_dummy_policy": True})
            self.model_cfg = cfg
            self.allow_dummy_policy = False
            self._lease = lease
            address = lease.address if lease is not None else address
            self._remote = XPolicyLabSessionClient(address)
            contract = self._remote._ckpt_contract()
            self._remote_preprocess = contract.get("preprocess")  # None on a service without the composed-canvas path
            if contract.get("flavor") != "xpolicylab":
                raise ProtocolError(f"{address} serves the {contract.get('flavor')!r} flavor, not 'xpolicylab'")
            if self.replan_steps is None:
                horizon = contract.get("inference_horizon")
                self.replan_steps = None if horizon is None else int(horizon)
            self._engine = self._remote
            self._wam_policy = _ProjectedByService()
            self._preprocessor = None
            print(f"[OpenWAM] shared session {address} | replan_steps={self.replan_steps or 'full chunk'}",
                  flush=True)

        def _conditions(self, payload: dict) -> dict:
            return payload  # the service runs the official `_conditions` on its side

        def _encode_obs(self, obs) -> dict:
            """Pre-composed canvas (2026-11-02): when the service reports a multiview preprocessor, compose the three
            cameras here with the same `assemble_multiview_layout` and upload only the canvas (~150 KB PNG instead of
            ~1.07 MB): the service's single-view twin preprocessor passes it to the engine untouched (crop_and_resize of a
            canvas already at the target size is the identity), so the model pixels are bit-identical."""
            payload = super()._encode_obs(obs)
            view = self._remote_preprocess
            if not (isinstance(view, dict) and view.get("multiview")):
                return payload
            from openwam.dataloader.transforms.multiview import assemble_multiview_layout

            layout = list(view["camera_layout"])
            images = payload["images"]
            frames = {layout[0]: images["head_camera"], layout[1]: images.get("left_wrist_camera"),
                      layout[2]: images.get("right_wrist_camera")}
            frames = {k: v for k, v in frames.items() if v is not None}
            canvas = assemble_multiview_layout(frames, camera_layout=layout, out_h=int(view["height"]),
                                               out_w=int(view["width"]))
            return {**payload, "images": {"composed_canvas": canvas}}

        def take_serving_timing(self) -> dict:
            return self._remote.take_timing()

        def recover_session(self) -> dict:
            """After a transport failure: the same session if it still answers on a fresh connection, else a new
            lease (the instance held before first, then the pool) and a fresh connection to it. Nothing is replayed:
            the runtime resends its observation on the next decision. Raises when neither works."""
            try:
                self._remote.reconnect()
                self._remote._ckpt_contract()
                return {"mode": "reconnected", "address": self._remote.address}
            except SharedTransportError as exc:
                lost = f"{type(exc).__name__}: {exc}"
            except ProtocolError as exc:
                if not any(code in str(exc) for code in SESSION_GONE_CODES):
                    raise
                lost = str(exc)
            if self._lease is None:
                raise SharedTransportError(f"shared OpenWAM session lost and no lease to renew it: {lost}")
            entry = self._lease.recover()
            self._remote.reconnect(self._lease.address)
            self._remote._ckpt_contract()
            return {"mode": "released", "address": self._remote.address, "lost": lost, **entry}

        def set_request_timeout(self, seconds: float) -> None:
            self._remote.set_request_timeout(seconds)

        def abort_inference(self) -> None:
            self._remote.abort_request()

        def shutdown(self) -> None:
            self._remote.shutdown()
            if self._lease is not None:
                self._lease.release()

    RemoteModel.__name__ = RemoteModel.__qualname__ = f"Remote{official_model.__name__}"
    return RemoteModel
