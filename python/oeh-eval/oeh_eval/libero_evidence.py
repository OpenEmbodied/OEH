"""Live campaign sidecar for the LIBERO family, written by the simulator-side client.

Both conditions record the payload the pinned OpenWAM client passes to its
transport (``images``/``prompt``/``state``; images kept as the decoded PNG bytes
it sent) and the native 7-D actions the official loop submits to ``env.step``.
The direct shims below change nothing: same transport calls, same actions, same
returns. Native success is never read here. Runs in the py3.10 simulator envs.
"""

from __future__ import annotations

import base64
import binascii
import os
from pathlib import Path
import time
from typing import Any, Iterable, Mapping

from .record import encoded, sha_bytes, sha_file

WIRE_FIELDS = ("images", "prompt", "state")


def native_action(action: Any) -> list:
    """The submitted action as JSON numbers, dtype values unchanged."""
    import numpy as np
    return np.asarray(action).reshape(-1).tolist()


class WireEvidence:
    """Single writer of one attempt's `OEH_EVAL_EVENTS` sidecar."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        self.directory = path.parent / "policy-observations"
        self.directory.mkdir(exist_ok=False)
        self.observations = 0
        self.actions = 0
        self.settle_steps = 0
        self.settle_actions: set[str] = set()
        self.policy_active = False

    def append(self, kind: str, payload: Mapping[str, Any], **extra: Any) -> None:
        row = {"kind": kind, "payload": dict(payload), "mono_ns": time.monotonic_ns(), **extra}
        with self.path.open("ab") as stream:
            stream.write(encoded(row))
            stream.flush()
            os.fsync(stream.fileno())

    def observation(self, payload: Mapping[str, Any]) -> str:
        """Record the exact policy request; every key it carries is kept."""
        if not isinstance(payload, Mapping):
            raise ValueError("LIBERO policy payload must be a mapping")
        index = self.observations
        files = []
        descriptor: dict[str, Any] = {}
        for key, value in payload.items():
            if key != "images":
                descriptor[str(key)] = value
                continue
            if not isinstance(value, Mapping):
                raise ValueError("LIBERO images must be a mapping of camera slots")
            images: dict[str, Any] = {}
            for slot, image in value.items():
                if image is None:
                    images[str(slot)] = None
                    continue
                try:
                    raw = base64.b64decode(image, validate=True)
                except (TypeError, ValueError, binascii.Error) as exc:
                    raise ValueError(f"{slot} is not base64 image data") from exc
                file = self.directory / f"{index:07d}-{slot}.png"
                with file.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                digest = sha_file(file)
                files.append({"path": str(file.relative_to(self.path.parent)), "sha256": digest,
                              "label": f"images/{slot}", "bytes": len(raw)})
                images[str(slot)] = {"png_sha256": digest, "bytes": len(raw)}
            descriptor["images"] = images
        digest = sha_bytes(encoded(descriptor))
        self.append("observation", {"index": index, "sha256": digest, "fields": sorted(descriptor),
                                    "descriptor": descriptor, "files": files})
        self.observations += 1
        return digest

    def settle(self, action: Any) -> None:
        """A pre-policy native step of the official settle phase (counted, not a policy action)."""
        self.settle_steps += 1
        self.settle_actions.add(sha_bytes(encoded(native_action(action))))

    def policy_started(self) -> None:
        self.policy_active = True
        self.append("native_settle", {"steps": self.settle_steps,
                                      "action_sha256": sorted(self.settle_actions)})

    def proposed(self, action: Any) -> int:
        value = native_action(action)
        index = self.actions
        self.append("action_proposed", {"index": index, "action": value,
                                        "sha256": sha_bytes(encoded(value))})
        self.actions += 1
        return index

    def forward(self, rows: Iterable[Any], source: str) -> None:
        """Append policy-process events in the order that process emitted them."""
        for row in rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("kind"), str) or \
                    not isinstance(row.get("payload"), Mapping):
                raise ValueError("forwarded policy event needs kind and payload")
            self.append(row["kind"], row["payload"], source=source, source_mono_ns=row.get("mono_ns"))


class RecordingClient:
    """Transparent stand-in for the official `WSPolicyClient` in `OpenWAMLiberoPolicy`."""

    def __init__(self, official: Any, evidence: WireEvidence):
        self.official = official
        self.evidence = evidence

    def __getattr__(self, name: str) -> Any:
        return getattr(self.official, name)

    def ping(self) -> Any:
        return self.official.ping()

    def reset(self) -> Any:
        reply = self.official.reset()
        if isinstance(reply, Mapping) and reply.get("type") == "reset_ack":
            self.evidence.policy_started()
        return reply

    def predict(self, payload: Any) -> Any:
        self.evidence.observation(payload)
        started = time.monotonic_ns()
        reply = self.official.predict(payload)
        action = reply.get("action") if isinstance(reply, Mapping) else None
        self.evidence.append("model_call", {"method": "predict",
                                            "duration_ms": (time.monotonic_ns() - started) / 1e6,
                                            "response_sha256": sha_bytes(encoded(action))
                                            if isinstance(action, list) else None})
        return reply

    def close(self) -> Any:
        return self.official.close()


class RecordingEnv:
    """Transparent proxy of the official LIBERO env: records policy-phase `step` actions."""

    def __init__(self, env: Any, evidence: WireEvidence):
        self.env = env
        self.evidence = evidence

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def step(self, action: Any) -> Any:
        if not self.evidence.policy_active:
            self.evidence.settle(action)
            return self.env.step(action)
        index = self.evidence.proposed(action)
        started = time.monotonic_ns()
        result = self.env.step(action)
        self.evidence.append("native_step_completed", {"action_index": index,
                                                       "duration_ns": time.monotonic_ns() - started})
        return result
