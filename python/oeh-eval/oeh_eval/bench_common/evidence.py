"""The attempt's policy event sidecar (`policy-events.jsonl`), in the schema the campaign importer checks.

`EvidenceLog` writes what a benchmark's client recorded: each observation handed to the policy (every array saved to
`policy-observations/`, the descriptor hashed, optionally bound to the OEH `policy_input` digest) and each native
action the policy proposed. A benchmark adds its own `initial_layout` fingerprint in a subclass (RoboTwin's actor
poses in `oeh_eval.robotwin_evidence`, RoboCasa GR1's scene in `oeh_eval.robocasa_gr1_evidence`). Nothing here changes
an observation or an action, and nothing reads success.

Moved unchanged from `oeh_eval.robotwin_evidence`, which re-exports `plain`, `policy_input_digest` and `action_value`
and subclasses `EvidenceLog` with RoboTwin's `initial_layout`.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from ..record import encoded, sha_bytes, sha_file


def plain(value: Any) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        return plain(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def policy_input_digest(projected: Mapping[str, Any]) -> str:
    """`oeh_policy.contracts.observation_digest`: raw array bytes with shape and dtype, never JSON pixels."""
    import numpy as np

    def walk(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return {"sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                    "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, Mapping):
            return {k: walk(v) for k, v in value.items()}
        return value
    return sha_bytes(encoded(walk(projected)))


def action_value(action: Any) -> Any:
    """The submitted native vector as JSON; a non-finite value is kept visible rather than dropped."""
    value = plain(action)
    flat = value if isinstance(value, list) else [value]
    if all(isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item) for item in flat):
        return value
    return {"nonfinite_action": [repr(item) for item in flat]}


class EvidenceLog:
    """The attempt's policy event sidecar. The benchmark's client creates it before any policy code runs."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("x", encoding="utf-8"):  # one sidecar per attempt; an existing file means a reused attempt
            pass
        self.directory = self.path.parent / "policy-observations"
        self.directory.mkdir(exist_ok=False)
        self.observations = 0
        self.proposals = 0

    def append(self, kind: str, payload: Mapping[str, Any]) -> None:
        row = {"kind": kind, "payload": plain(payload), "mono_ns": time.monotonic_ns()}
        with self.path.open("ab") as stream:
            stream.write(encoded(row))
            stream.flush()
            os.fsync(stream.fileno())

    def observation(self, projected: Mapping[str, Any], *, native_step: int,
                    bind_policy_input: bool) -> tuple[str, str]:
        """Materialize every array, hash the descriptor; bind it to the OEH `policy_input` when asked."""
        import numpy as np
        index = self.observations
        files: list[dict[str, Any]] = []

        def save(value: Any, label: str) -> Any:
            if isinstance(value, np.ndarray):
                file = self.directory / f"{index:07d}-{len(files):03d}.npy"
                with file.open("xb") as stream:
                    np.save(stream, value, allow_pickle=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                digest = sha_file(file)
                files.append({"path": str(file.relative_to(self.path.parent)), "sha256": digest,
                              "shape": list(value.shape), "dtype": str(value.dtype), "label": label})
                return {"array_sha256": digest, "shape": list(value.shape), "dtype": str(value.dtype)}
            if isinstance(value, Mapping):
                return {str(k): save(v, f"{label}/{k}") for k, v in value.items()}
            return plain(value)

        descriptor = save(projected, "obs")
        digest = sha_bytes(encoded(descriptor))
        bound = policy_input_digest(projected)
        payload = {"index": index, "sha256": digest, "fields": sorted(projected), "descriptor": descriptor,
                   "files": files, "native_step": native_step}
        if bind_policy_input:
            payload["policy_input_sha256"] = bound
        self.append("observation", payload)
        self.observations += 1
        return digest, bound

    def proposed(self, value: Any, digest: str) -> int:
        index = self.proposals
        self.append("action_proposed", {"index": index, "sha256": digest, "action": value})
        self.proposals += 1
        return index
