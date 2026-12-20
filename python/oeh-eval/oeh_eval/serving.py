"""How an attempt reaches OpenWAM: its own server (``exclusive``, every campaign before 2026-10-07) or a session of
the shared service on its GPU (``shared``, ``oeh_eval.shared_openwam``; docs/shared-openwam/eval-design.md).

A condition declares it in ``compute.serving``::

    serving: {mode: shared, sessions_per_gpu: 4, manifest_root: /workspace/oeh-campaign/serving}

and ``compute.concurrency`` is then the number of attempts this pod runs at once (runners), no longer frozen at 1.
No ``serving`` (or ``{mode: exclusive}``) is the exclusive layout and keeps concurrency 1. The service's address is
not in the card: ports and service id change on every start, so the attempt reads the manifest the service wrote,
``<manifest_root>/<hostname>/gpu<policy_gpu>.json``, and checks the service's identity against its campaign before
it leases a session (``static_issues`` and ``live_issues`` in preflight, ``Lease`` in the launcher).

The launcher writes ``openwam-session.json`` next to the attempt's sidecar: the lease, the identity it was checked
against and the release summary (generates, queue and GPU time). The campaign seals it and the ``serving`` event,
whose ``net_wall_seconds`` is the attempt's wall time minus the time its calls waited for another session's generate.

With ``service_pool`` the services run on other pods of the same private network (inference pods; 2026-10-08,
simulators and inference on separate GPUs)::

    serving: {mode: shared, sessions_per_gpu: 8, manifest_root: /workspace/oeh-campaign/serving, service_pool: infer}

The pool is a name, not an address, so the lock does not change when inference pods come and go. Every service
instance on an inference pod (one or more per GPU, ``serve-openwam --instance``) serves on 0.0.0.0, advertises the
pod's private-network name (``<pod id>.runpod.internal`` on RunPod) and writes
``<manifest_root>/<pool>/<hostname>-gpu<k>-<i>.json`` on the shared volume. An attempt leases a session of the least
loaded instance in the pool that answers, whatever the runner's own host and GPU; ``sessions_per_gpu`` is then each
instance's session cap, and ``policy_gpu_model`` the inference GPU (``env_gpu_model`` the simulator's).

With ``pool_scope: host`` the pool is one multi-GPU pod's own (docs/robodojo-multigpu/README.md): some of its GPUs
serve, the others simulate, and nothing crosses the network::

    serving: {mode: shared, sessions_per_gpu: 12, manifest_root: /workspace/oeh-campaign/serving,
              service_pool: multigpu-l40s, pool_scope: host}

Each instance binds 127.0.0.1 and writes ``<manifest_root>/<pool>/<hostname>/<hostname>-gpu<k>-<i>.json``; an attempt
leases from its own host's directory only, so pods running the same lock at once never lease each other's services.
The services and the simulators share the pod, so one GPU model is frozen for both.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import re
import socket
from typing import Any, Mapping

from .compute import same_compute

MODES = ("exclusive", "shared", "external")
# external: the model runs in a resident server outside OEH's serving (a model backend plugin, e.g. WallX on its own GPU,
# oeh_policy.model.load_backend); no OpenWAM lease and no per-attempt OpenWAM server. Keys: mode, url (the server).
EXTERNAL_KEYS = frozenset({"mode", "url"})
FLAVORS = ("official", "xpolicylab")
SHARED_KEYS = frozenset({"mode", "sessions_per_gpu", "manifest_root"})
SHARED_OPTIONAL = frozenset({"flavor", "service_pool", "pool_scope"})  # flavor: set by the benchmark; a spec may
# write it out, and then it must match. service_pool: the services run on the pool's inference pods, not on the
# runner's; pool_scope (with a pool only): network (the default) or host, the runner's own pod's GPUs
POOL_SCOPES = ("network", "host")
SESSION_FILE = "openwam-session.json"
SESSION_SCHEMA = "oeh.eval.openwam_session.v1"
MANIFEST_SCHEMA = "oeh.shared_openwam.manifest.v1"
PING_SECONDS = 10.0

# backend.openwam's serving events (oeh_policy.backends.openwam.EVENTS), by role (oeh_policy.backends.EVENT_ROLES): the
# kinds the policy runtime writes into the event sidecar when the shared session's transport fails, which the campaign
# counts by role, never by name (docs/plugin-protocol.md R2.2; module C3). oeh_eval imports nothing of oeh_policy (an L1
# module may not import the L2 definition, and a campaign's identity covers only its oeh_eval EXECUTION_MODULES), so the
# evaluator spells the table here as well; oeh-policy's tests/test_backend_events.py holds the two spellings equal.
EVENTS = {"transport_retry": "shared_openwam_retry", "transport_failure": "shared_openwam_failure"}
EVENT_ROLE = {kind: role for role, kind in EVENTS.items()}
# What the campaign records for them and for the session record: bytes of every sealed attempt (the evidence_summary
# keys, the attachment name), so they keep OpenWAM's names; a backend-neutral name could only be a new key (R2.3).
EVIDENCE = {"transport_retry": "shared_openwam_retries", "transport_failure": "shared_openwam_failures"}
SESSION_ATTACHMENT = "openwam_session"


def block(compute: Mapping[str, Any] | None) -> dict[str, Any]:
    """The condition's serving block; an old card without one is exclusive."""
    serving = (compute or {}).get("serving")
    return dict(serving) if isinstance(serving, Mapping) else {"mode": "exclusive"}


def is_shared(compute: Mapping[str, Any] | None) -> bool:
    return block(compute).get("mode") == "shared"


def is_remote(compute: Mapping[str, Any] | None) -> bool:
    """Shared, with the services on the inference pods of a pool (``service_pool``), not on the runner's own pod."""
    return is_shared(compute) and bool(block(compute).get("service_pool")) and not host_scoped(block(compute))


def host_scoped(serving: Mapping[str, Any]) -> bool:
    """A pool of the runner's own pod (``pool_scope: host``): its instances serve on 127.0.0.1 to that pod only."""
    return bool(serving.get("service_pool")) and serving.get("pool_scope") == "host"


def static_issues(compute: Mapping[str, Any], flavor: str) -> list[str]:
    """What the frozen card alone says is wrong (replaces the frozen `concurrency == 1` check)."""
    serving, concurrency = compute.get("serving"), compute.get("concurrency")
    if serving is None:
        serving = {"mode": "exclusive"}
    if not isinstance(serving, Mapping) or serving.get("mode") not in MODES:
        return [f"compute.serving.mode must be one of {list(MODES)}"]
    if serving["mode"] == "external":
        issues = [] if set(serving) == EXTERNAL_KEYS else [f"external serving takes exactly {sorted(EXTERNAL_KEYS)}"]
        if not str(serving.get("url", "")).startswith(("ws://", "wss://")):
            issues.append("external serving needs a ws:// url")
        return issues
    if serving["mode"] == "exclusive":
        issues = [] if set(serving) == {"mode"} else ["exclusive serving takes no other compute.serving keys"]
        if concurrency != 1:
            issues.append("exclusive serving runs one attempt at a time: compute.concurrency must be 1")
        return issues
    issues = []
    if not SHARED_KEYS <= set(serving) <= SHARED_KEYS | SHARED_OPTIONAL:
        issues.append(f"shared serving needs {sorted(SHARED_KEYS)} (and optionally {sorted(SHARED_OPTIONAL)})")
    if type(serving.get("sessions_per_gpu")) is not int or serving["sessions_per_gpu"] < 1:
        issues.append("compute.serving.sessions_per_gpu must be a positive integer")
    if serving.get("flavor", flavor) != flavor:
        issues.append(f"compute.serving.flavor must be {flavor!r} for this benchmark, not {serving.get('flavor')!r}")
    root = serving.get("manifest_root")
    if not isinstance(root, str) or not os.path.isabs(root):
        issues.append("compute.serving.manifest_root must be an absolute path")
    if type(concurrency) is not int or concurrency < 1:
        issues.append("compute.concurrency must be a positive integer")
    pool = serving.get("service_pool")
    if pool is not None and (not isinstance(pool, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pool)):
        issues.append("compute.serving.service_pool must be a name (letters, digits, _ . -)")
    if "pool_scope" in serving and (pool is None or serving["pool_scope"] not in POOL_SCOPES):
        issues.append(f"compute.serving.pool_scope must be one of {list(POOL_SCOPES)}, and only with a service_pool")
    return issues


def manifest_path(serving: Mapping[str, Any], gpu: int, hostname: str | None = None) -> Path:
    """Where an attempt finds its service: this host's GPU's manifest, or with ``service_pool`` the pool's directory
    of every instance's manifest (the attempt's own GPU does not matter; its host does only for a host-scoped pool)."""
    if host_scoped(serving):
        return Path(serving["manifest_root"]) / serving["service_pool"] / (hostname or socket.gethostname())
    if serving.get("service_pool"):
        return Path(serving["manifest_root"]) / serving["service_pool"]
    return Path(serving["manifest_root"]) / (hostname or socket.gethostname()) / f"gpu{gpu}.json"


def instance_manifest(serving: Mapping[str, Any], gpu: int, instance: int = 0, hostname: str | None = None) -> Path:
    """The manifest one service instance writes."""
    if serving.get("service_pool"):
        return manifest_path(serving, gpu, hostname) / f"{hostname or socket.gethostname()}-gpu{gpu}-{instance}.json"
    if instance:
        raise ValueError("several instances per GPU need compute.serving.service_pool (remote serving)")
    return manifest_path(serving, gpu, hostname)


def _init_environment() -> dict[str, str]:
    """PID 1's environment: RunPod sets RUNPOD_POD_ID there, and an ssh or tmux shell on the pod does not inherit it."""
    try:
        raw = Path("/proc/1/environ").read_bytes()
    except OSError:
        return {}
    return dict(item.split("=", 1) for item in raw.decode(errors="replace").split("\0") if "=" in item)


def advertised_host() -> str:
    """The name other pods of the private network reach this one by: ``<pod id>.runpod.internal`` on RunPod
    (Global Networking), else the host name."""
    pod = os.environ.get("RUNPOD_POD_ID") or _init_environment().get("RUNPOD_POD_ID")
    return f"{pod}.runpod.internal" if pod else socket.gethostname()


def manifests(path: Path, label: str | None = None) -> list[Path]:
    """The manifests a lease may use: the file itself, or every instance manifest in the directory (``label`` names
    the pool in messages; default the directory's name)."""
    if path.suffix != ".json":  # a pool's directory
        found = sorted(p for p in path.glob("*.json") if p.is_file())
        if not found:
            raise ValueError(f"no shared OpenWAM service in pool {label or path.name}: {path} has no manifest "
                             "(start them first)")
        return found
    return [path]


def read_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no shared OpenWAM service on this host: {path} does not exist (start it first)") from None
    except (OSError, ValueError) as exc:
        raise ValueError(f"shared OpenWAM manifest {path} unreadable: {exc}") from None
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path} is not a {MANIFEST_SCHEMA} manifest")
    return manifest


def control_url(manifest: Mapping[str, Any]) -> str:
    service = manifest["service"]
    host = service.get("host") or "127.0.0.1"
    return f"ws://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{service['control_port']}"


def _connect(url: str, timeout: float):
    import inspect

    from websockets.sync.client import connect

    # Only the options this websockets names (12.0 has neither `proxy` nor keepalive; 13.x hands unknown ones to
    # socket.create_connection); from 15 on `proxy` defaults to HTTP(S)_PROXY, 127.0.0.1 included unless no_proxy.
    named = {name for name, p in inspect.signature(connect).parameters.items() if p.kind is p.KEYWORD_ONLY}
    # A lease remains idle while the policy reviews a chunk. A transient delayed
    # pong must not revoke it and close its data session. SSH supplies transport
    # liveness; explicit control requests retain their receive deadline.
    options = {"max_size": None, "open_timeout": timeout, "close_timeout": timeout,
               "proxy": None, "ping_interval": None}
    return connect(url, **{k: v for k, v in options.items() if k in named})


def _ask(connection, message: Mapping[str, Any], timeout: float) -> dict[str, Any]:
    connection.send(json.dumps(message))
    return json.loads(connection.recv(timeout=timeout))


def ping(manifest: Mapping[str, Any], timeout: float = PING_SECONDS) -> dict[str, Any]:
    with _connect(control_url(manifest), timeout) as connection:
        return _ask(connection, {"type": "ping"}, timeout)


def identity_issues(identity: Mapping[str, Any], serving: Mapping[str, Any], compute: Mapping[str, Any],
                    expected_policy: Mapping[str, Any] | None, flavor: str,
                    server_sha256: str | None = None) -> list[str]:
    """The running service against the campaign: flavor, session cap, the server source and what the engine was
    built from, the GPU."""
    from .runtime_config import policy_differences

    issues = []
    if server_sha256 is not None and identity.get("server_sha256") != server_sha256:
        issues.append(f"the shared service runs openwam/deploy/server.py {identity.get('server_sha256')}, the "
                      f"campaign froze {server_sha256}")
    if identity.get("flavor") != flavor:
        issues.append(f"the shared service's flavor is {identity.get('flavor')!r}, this benchmark needs {flavor!r}")
    if identity.get("max_sessions") != serving["sessions_per_gpu"]:
        issues.append(f"the shared service serves {identity.get('max_sessions')} sessions, the condition freezes "
                      f"sessions_per_gpu {serving['sessions_per_gpu']}")
    if identity.get("flavor") != flavor:
        pass  # another flavor's engine is described in other terms; the flavor issue above refuses it
    elif expected_policy is not None and flavor == "xpolicylab":
        view = identity.get("xpolicylab_view")
        if not isinstance(view, Mapping):
            issues.append("the shared service does not report what its engine was built from")
        else:
            issues.extend(f"the shared service's engine differs from the campaign: {key}: the service has "
                          f"{view.get(key)!r}, the campaign {value!r}"
                          for key, value in sorted(expected_policy.items()) if view.get(key) != value)
    elif expected_policy is not None:
        view = identity.get("server_view")
        if not isinstance(view, Mapping):
            issues.append("the shared service does not report what its engine was built from")
        else:
            issues.extend(f"the shared service's engine differs from the campaign: {item}"
                          for item in policy_differences(view, expected_policy))
    gpu = identity.get("gpu") or {}
    if gpu.get("error"):
        issues.append(f"the shared service could not identify its GPU: {gpu['error']}")
    elif not same_compute(compute.get("policy_gpu_model"), compute.get("driver_version"), gpu.get("name"),
                          gpu.get("driver_version")):
        issues.append(f"the shared service runs on {gpu.get('name')} driver {gpu.get('driver_version')}, the condition "
                      f"froze {compute.get('policy_gpu_model')} driver {compute.get('driver_version')}")
    return issues


def live_issues(compute: Mapping[str, Any], expected_policy: Mapping[str, Any] | None, flavor: str, *,
                server_sha256: str | None = None, hostname: str | None = None,
                timeout: float = PING_SECONDS) -> list[str]:
    """Preflight on the runner's host: the manifest exists, the service in it answers with the identity it wrote,
    and that identity matches the campaign. A lease checks the identity hash once more.

    In a pool of several instances an instance that is gone, does not answer or answers as another service (being
    restarted) is skipped as long as another instance is healthy, as ``Lease.acquire`` skips it; an instance that
    answers with an identity the campaign did not freeze is always an issue."""
    serving = block(compute)
    label = f"{serving['service_pool']} on {hostname or socket.gethostname()}" if host_scoped(serving) else None
    try:
        paths = manifests(manifest_path(serving, compute["policy_gpu"], hostname), label)
    except (ValueError, OSError) as exc:
        return [f"shared OpenWAM service: {exc}"]
    issues, unreachable, healthy = [], [], 0
    for path in paths:
        name = f"{path.parent.name}/{path.name}: " if len(paths) > 1 or is_remote(compute) else ""
        try:
            manifest = read_manifest(path)
            pong = ping(manifest, timeout)
        except (ValueError, OSError, TimeoutError, ImportError) as exc:
            unreachable.append(f"shared OpenWAM service {name}{exc}")
            continue
        except Exception as exc:  # noqa: BLE001 - websockets' own errors (a refused handshake, a closed connection)
            unreachable.append(f"shared OpenWAM service {name}did not answer: {type(exc).__name__}: {exc}")
            continue
        if (pong.get("identity_sha256"), pong.get("service_id")) != (manifest.get("identity_sha256"),
                                                                      manifest["service"].get("service_id")):
            unreachable.append(f"{name}the shared OpenWAM service answering is not the one its manifest describes "
                               "(restarted? stale file)")
            continue
        found = [name + issue for issue in identity_issues(manifest.get("identity") or {}, serving, compute,
                                                           expected_policy, flavor, server_sha256)]
        issues.extend(found)
        healthy += not found
    return issues if healthy else unreachable + issues


class Lease:
    """One session of the shared service for one attempt, held for as long as the control connection is open::

        with Lease(manifest_path, attempt_id) as lease:
            run the client against lease.port
        lease.record  # what to write to openwam-session.json
    """

    def __init__(self, manifest: Path, attempt: str, *, timeout: float = PING_SECONDS):
        self.manifest_path, self.attempt, self.timeout = manifest, attempt, timeout
        self.tried: list[dict[str, Any]] = []  # remote serving: the instances asked before the one that leased
        self.manifest: dict[str, Any] | None = None
        self.ack: dict[str, Any] | None = None
        self.released: dict[str, Any] | None = None
        self.release_error: str | None = None
        self._connection = None
        self.leased_manifest: Path | None = None
        self.started_at: str | None = None
        self.ended_at: str | None = None

    @property
    def host(self) -> str:
        return control_url(self.manifest).split("://", 1)[1].rsplit(":", 1)[0]

    @property
    def port(self) -> int:
        return int(self.ack["port"])

    def acquire(self) -> "Lease":
        """Lease a session of the manifest's service; given a directory (remote serving), of the least loaded
        instance that answers, trying the next one when an instance is full or gone."""
        paths = manifests(self.manifest_path)
        if len(paths) == 1:
            return self._acquire(paths[0])
        loads = []
        for path in paths:
            try:
                manifest = read_manifest(path)
                sessions = ping(manifest, self.timeout).get("sessions") or {}
                loads.append((sessions.get("open", 0) / max(1, sessions.get("max") or 1), str(path), path))
            except Exception as exc:  # noqa: BLE001 - a dead instance is skipped, the others may still serve
                self.tried.append({"manifest": str(path), "error": f"{type(exc).__name__}: {exc}"})
        for _, _, path in sorted(loads):
            try:
                return self._acquire(path)
            except Exception as exc:  # noqa: BLE001 - full since the ping, or restarted: the next instance
                self.tried.append({"manifest": str(path), "error": f"{type(exc).__name__}: {exc}"})
        raise RuntimeError(f"no instance of pool {self.manifest_path.name} leased a session: "
                           + "; ".join(f"{Path(t['manifest']).name}: {t['error']}" for t in self.tried))

    def _acquire(self, path: Path) -> "Lease":
        self.manifest = read_manifest(path)
        self._connection = _connect(control_url(self.manifest), self.timeout).__enter__()
        ack = _ask(self._connection, {"type": "lease", "attempt": self.attempt}, self.timeout)
        if ack.get("type") != "lease_ack":
            self._connection.close()
            self._connection = None
            raise RuntimeError(f"shared OpenWAM service refused the lease: {ack.get('code')}: {ack.get('message')}")
        if ack.get("identity_sha256") != self.manifest.get("identity_sha256") or \
                ack.get("service_id") != self.manifest["service"].get("service_id"):
            self._connection.close()
            self._connection = None
            raise RuntimeError("the shared OpenWAM service that leased is not the one its manifest describes")
        self.ack, self.leased_manifest = ack, path
        self.started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        return self

    def release(self) -> None:
        if self._connection is None:
            return
        try:
            reply = _ask(self._connection, {"type": "release"}, self.timeout)
            if reply.get("type") == "release_ack":
                self.released = reply
            else:
                self.release_error = f"{reply.get('code')}: {reply.get('message')}"
        except Exception as exc:  # noqa: BLE001 - the session is freed when the connection closes anyway
            self.release_error = f"{type(exc).__name__}: {exc}"
        finally:
            self.ended_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "Lease":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()

    @property
    def record(self) -> dict[str, Any]:
        manifest = self.manifest or {}
        return {"schema": SESSION_SCHEMA, "mode": "shared",
                "manifest": str(self.leased_manifest or self.manifest_path), "tried": self.tried,
                "identity": manifest.get("identity"), "identity_sha256": manifest.get("identity_sha256"),
                "service": manifest.get("service"), "lease": self.ack, "release": self.released,
                "release_error": self.release_error, "started_at": self.started_at, "ended_at": self.ended_at}


def write_record(directory: Path, record: Mapping[str, Any]) -> Path:
    path = directory / SESSION_FILE
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def summary(record: Mapping[str, Any] | None, wall_seconds: float | None) -> dict[str, Any]:
    """The `serving` event of a shared attempt: which service and session, and the attempt's time net of queueing."""
    record = record or {}
    lease, released = record.get("lease") or {}, record.get("release") or {}
    queue_ms = released.get("queue_ms_total")
    net = None
    if isinstance(wall_seconds, (int, float)) and isinstance(queue_ms, (int, float)):
        net = max(0.0, wall_seconds - queue_ms / 1000)
    return {"mode": "shared", "service_id": (record.get("service") or {}).get("service_id"),
            "identity_sha256": record.get("identity_sha256"), "session": lease.get("session"),
            "port": lease.get("port"), "open_sessions_at_lease": lease.get("open_sessions"),
            "generates": released.get("generates"), "queue_ms_total": queue_ms,
            "queue_ms_max": released.get("queue_ms_max"), "gpu_ms_total": released.get("gpu_ms_total"),
            "release_error": record.get("release_error"), "error": record.get("error"),
            "wall_seconds": wall_seconds, "net_wall_seconds": net}


DEFAULT_PORT = 18848  # the control port of GPU 0's service; GPU k uses DEFAULT_PORT + 100 * k, instance i + 20 * i
INSTANCE_STRIDE = 20


def service_command(config_path: Path, *, condition: str | None = None, gpu: int | None = None,
                    port: int | None = None, warmup_obs: Path | None = None,
                    hostname: str | None = None, instance: int = 0,
                    advertise: str | None = None) -> dict[str, Any]:
    """The command that starts one GPU's shared OpenWAM service for a compiled case config (any case of the lock:
    every case of a benchmark builds the same engine). The service gets the condition's official server arguments
    (the benchmark adapter's `shared_service`), its session cap, and the manifest and ledger paths its attempts
    will look for on this host."""
    from .registry import load_config

    config = load_config(config_path)
    candidates = [cid for cid, spec in config.conditions.items() if is_shared(spec.compute)]
    if condition is not None:
        candidates = [cid for cid in candidates if cid == condition]
    if not candidates:
        raise ValueError(f"{config_path}: no condition{' ' + condition if condition else ''} declares shared serving")
    spec = config.conditions[candidates[0]]
    scenario = config.make_scenario()
    if not hasattr(scenario, "shared_service"):
        raise ValueError(f"{type(scenario).__name__}: shared serving is not wired for this benchmark")
    layout, gpu = block(spec.compute), spec.compute["policy_gpu"] if gpu is None else gpu
    if layout["sessions_per_gpu"] >= INSTANCE_STRIDE:
        raise ValueError(f"at most {INSTANCE_STRIDE - 1} sessions per service (its ports are P+1 .. P+N)")
    port = DEFAULT_PORT + 100 * gpu + INSTANCE_STRIDE * instance if port is None else port
    service = scenario.shared_service(spec)
    manifest = instance_manifest(layout, gpu, instance, hostname)
    remote = is_remote({"serving": layout})  # a host-scoped pool serves this pod only: 127.0.0.1, as per-host serving
    # The flavor's own arguments (default: the official flavor's), then the official server's after `--`.
    flavor_args = service.get("args") or ["--openwam-root", service["openwam_root"],
                                          "--server-sha256", service["server_sha256"]]
    own = [*(str(item).replace("{port}", str(port)) for item in flavor_args),
           "--max-sessions", str(layout["sessions_per_gpu"]), "--manifest", str(manifest),
           "--ledger", str(manifest.parent / f"ledger-{manifest.stem}"), "--gpu", str(gpu)]
    if remote:  # the simulator pods connect over the private network
        own += ["--host", "0.0.0.0", "--advertise", advertise or advertised_host()]
    if warmup_obs is not None:
        own += ["--warmup-obs", str(Path(warmup_obs).resolve())]
    argv = [service["python"], "-m", "oeh_eval.shared_openwam", *own]
    if service.get("official"):
        official = [str(item).replace("{port}", str(port)) for item in service["official"]]
        if remote and "--host" in official:  # the official server's own bind address (not in its identity)
            official[official.index("--host") + 1] = "0.0.0.0"
        argv += ["--", *official]
    env = dict(service["env"])
    if os.environ.get("PYTHONPATH"):  # the evaluator's own path, so the policy env imports this oeh_eval
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), os.environ["PYTHONPATH"])))
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return {"argv": argv, "cwd": service["cwd"], "env": env, "manifest": str(manifest), "condition": candidates[0],
            "instance": instance,
            "control_port": port, "session_ports": [port + 1 + i for i in range(layout["sessions_per_gpu"])]}


def add_parser(sub) -> None:
    serve = sub.add_parser("serve-openwam", help="start this GPU's shared OpenWAM service for a compiled case config")
    serve.add_argument("--config", type=Path, required=True,
                       help="a compiled campaign config of the lock (any case of the benchmark)")
    serve.add_argument("--condition", help="the shared condition whose server arguments to use (default: the first)")
    serve.add_argument("--gpu", type=int, help="physical GPU index (default: the condition's policy_gpu)")
    serve.add_argument("--port", type=int,
                       help=f"control port (default {DEFAULT_PORT} + 100 * gpu + {INSTANCE_STRIDE} * instance)")
    serve.add_argument("--instance", type=int, default=0,
                       help="remote serving (service_pool): this GPU's instance number, for several per GPU")
    serve.add_argument("--advertise", help="remote serving: the name runners reach this pod by (default "
                                           "<RUNPOD_POD_ID>.runpod.internal, else the host name)")
    serve.add_argument("--warmup-obs", type=Path, help="an official obs message (JSON) run once before serving")
    serve.add_argument("--print", action="store_true", help="print the command instead of running it")


def main(args) -> int:
    command = service_command(args.config, condition=args.condition, gpu=args.gpu, port=args.port,
                              warmup_obs=args.warmup_obs, instance=args.instance,
                              advertise=args.advertise)
    if args.print:
        print(json.dumps(command, indent=2, sort_keys=True))
        return 0
    print(f"[oeh-eval serve-openwam] {' '.join(command['argv'])}", flush=True)
    os.chdir(command["cwd"])
    os.execve(command["argv"][0], command["argv"], {**os.environ, **command["env"]})
    return 1  # not reached


def external_issues(compute: Mapping[str, Any], timeout: float = PING_SECONDS) -> list[str]:
    """Preflight of an external model server: its url accepts a websocket connection (nothing is sent)."""
    url = block(compute).get("url")
    try:
        from websockets.sync.client import connect
        with connect(url, open_timeout=timeout, close_timeout=timeout):
            return []
    except Exception as exc:  # noqa: BLE001 - refused, unreachable or not a websocket server
        return [f"external model server {url}: {type(exc).__name__}: {exc}"]
