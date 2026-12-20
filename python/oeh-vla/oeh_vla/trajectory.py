"""Lossless, append-first episode archives. NumPy is the only dependency.

This is an archival schema, not an OpenWAM training dataset. Finalization seals
payload hashes; an interrupted process leaves a recognizable in-progress archive.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "oeh.trajectory.v1"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _json(value: Any) -> Any:
    """Take an owned JSON snapshot; never serialize arbitrary objects/pickle."""
    def default(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(f"not JSON serializable: {type(item).__name__}")
    return json.loads(json.dumps(value, default=default, allow_nan=False))


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return _json(value)


def _dump(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _array(value: Any, name: str, shape=None) -> np.ndarray:
    result = np.asarray(value)
    if result.dtype.kind not in "fiu" or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite real numbers")
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    return result


def _atomic(path: Path, content: bytes) -> None:
    pending = path.with_name(path.name + ".tmp")
    with pending.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(value: Mapping) -> dict:
    result = _mapping(value, "metadata")
    required = {"episode_id", "task", "seed", "reset", "model", "source", "action_space", "data_kind"}
    if not isinstance(result, dict) or required - result.keys():
        raise ValueError(f"metadata requires {sorted(required)}")
    for key in ("episode_id", "task"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError(f"metadata {key} must be a nonempty string")
    for key in ("reset", "model", "source", "action_space"):
        if not isinstance(result[key], dict) or not result[key]:
            raise ValueError(f"metadata {key} must be a nonempty identity object")
    _integer(result["seed"], "seed")
    dimension = _integer(result["action_space"].get("dimension"), "action_space.dimension")
    if not dimension or not result["action_space"].get("id"):
        raise ValueError("action_space requires an id and positive dimension")
    if result["data_kind"] not in {"simulation", "real", "synthetic", "replay"}:
        raise ValueError("unsupported data_kind")
    result.setdefault("training_eligible", False)
    if not isinstance(result["training_eligible"], bool):
        raise ValueError("training_eligible must be boolean")
    if result["training_eligible"] and result["data_kind"] in {"synthetic", "replay"}:
        raise ValueError("synthetic/replay archives cannot be training eligible")
    result.setdefault("max_camera_skew_ns", 0)
    _integer(result["max_camera_skew_ns"], "max_camera_skew_ns")
    return result


class EpisodeWriter:
    """Create a new archive; paths must not exist, and writes never overwrite it.

    ``state`` and actions preserve dtype and values. Cameras must be HWC uint8
    RGB under the three policy names. ``extra_state`` is an explicit allowlist
    of additional proprioception (e.g. achieved EEF pose), never simulator state.
    Metadata must identify task/seed/reset/model/source/action-space/data kind.
    """

    def __init__(self, path: str | Path, metadata: Mapping):
        self.metadata = _metadata(metadata)
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "arrays").mkdir()
        self._observations: dict[int, dict] = {}
        self._proposals: list[dict] = []
        self._transitions: list[dict] = []
        self._events: list[dict] = []
        self._closed = False
        self._manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "in_progress",
            "created_timestamp_ns": time.time_ns(),
            "metadata": self.metadata,
            "native_outcome": None,
            "openwam_loader_validated": False,
        }
        (self.path / "records.jsonl").touch(exist_ok=False)
        _atomic(self.path / "manifest.json", _dump(self._manifest))

    def _check_open(self):
        if self._closed:
            raise ValueError("episode already finalized")

    def _save(self, name: str, value: np.ndarray) -> dict:
        relative = f"arrays/{name}.npy"
        path = self.path / relative
        with path.open("xb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        return {"path": relative, "dtype": value.dtype.str, "shape": list(value.shape)}

    def _append(self, record: dict):
        with (self.path / "records.jsonl").open("ab") as handle:
            handle.write(_dump(record))
            handle.flush()
            os.fsync(handle.fileno())

    def append_observation(self, *, observation_seq: int, state, cameras: Mapping,
                           timestamp_ns: int, sim_time_s: float | None = None,
                           camera_timestamps_ns: Mapping | None = None,
                           extra_state: Mapping | None = None,
                           metadata: Mapping | None = None) -> int:
        self._check_open()
        seq = _integer(observation_seq, "observation_seq")
        timestamp_ns = _integer(timestamp_ns, "timestamp_ns")
        if self._observations:
            previous = next(reversed(self._observations.values()))
            if seq <= previous["observation_seq"] or timestamp_ns < previous["timestamp_ns"]:
                raise ValueError("observation sequence/timestamps must increase")
            if sim_time_s is not None and previous["sim_time_s"] is not None and sim_time_s < previous["sim_time_s"]:
                raise ValueError("simulation time moved backwards")
        if sim_time_s is not None and (isinstance(sim_time_s, bool) or not isinstance(sim_time_s, (int, float)) or not math.isfinite(sim_time_s) or sim_time_s < 0):
            raise ValueError("sim_time_s must be finite and nonnegative")
        state = _array(state, "state", (self.metadata["action_space"]["dimension"],))
        if set(cameras) != set(CAMERAS):
            raise ValueError(f"cameras must contain exactly {CAMERAS}")
        rgb = {key: np.asarray(value) for key, value in cameras.items()}
        for key, value in rgb.items():
            if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3 or min(value.shape) <= 0:
                raise ValueError(f"{key} must be nonempty HWC uint8 RGB")
        inherited = camera_timestamps_ns is None
        stamps = dict({key: timestamp_ns for key in CAMERAS} if inherited else camera_timestamps_ns)
        if set(stamps) != set(CAMERAS):
            raise ValueError("camera timestamps must match camera keys")
        for key, value in stamps.items():
            _integer(value, key + " timestamp")
        if max([timestamp_ns, *stamps.values()]) - min([timestamp_ns, *stamps.values()]) > self.metadata["max_camera_skew_ns"]:
            raise ValueError("camera/state timestamps exceed synchronization tolerance")
        extra = {}
        for key, value in (extra_state or {}).items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise ValueError("extra_state names must be safe path components")
            extra[key] = _array(value, key)
        record = {"type": "observation", "observation_seq": seq, "timestamp_ns": timestamp_ns,
                  "sim_time_s": sim_time_s, "camera_timestamps_ns": stamps,
                  "camera_timestamp_origin": "inherited_capture_timestamp" if inherited else "sensor_timestamps",
                  "metadata": _mapping({} if metadata is None else metadata, "observation metadata")}
        record["state"] = self._save(f"obs-{seq}-state", state)
        record["cameras"] = {key: self._save(f"obs-{seq}-{key}", rgb[key]) for key in CAMERAS}
        record["extra_state"] = {key: self._save(f"obs-{seq}-extra-{key}", value) for key, value in extra.items()}
        self._append(record)
        self._observations[seq] = record
        return seq

    def append_proposal(self, proposal: Mapping) -> int:
        self._check_open()
        payload = dict(proposal)
        actions = _array(payload.pop("actions", None), "proposal actions")
        dimension = self.metadata["action_space"]["dimension"]
        if actions.ndim != 2 or actions.shape[1] != dimension or not len(actions):
            raise ValueError("proposal actions must be a nonempty horizon by action dimension array")
        payload = _json(payload)
        _validate_proposal(payload, actions, self.metadata, self._observations)
        proposal_id = len(self._proposals)
        record = {"type": "proposal", "proposal_id": proposal_id, "proposal": payload,
                  "recorded_timestamp_ns": time.time_ns(),
                  "actions": self._save(f"proposal-{proposal_id}", actions)}
        self._append(record)
        self._proposals.append(record)
        return proposal_id

    def append_transition(self, *, pre_seq: int, post_seq: int | None, proposed_action,
                          executed_action, timestamp_ns: int, proposal_id: int | None = None,
                          action_index: int | None = None, status: str = "executed",
                          metadata: Mapping | None = None) -> int:
        self._check_open()
        dimension = self.metadata["action_space"]["dimension"]
        proposed = _array(proposed_action, "proposed_action", (dimension,))
        executed = None if executed_action is None else _array(executed_action, "executed_action", (dimension,))
        record = {"type": "transition", "transition_id": len(self._transitions),
                  "pre_seq": pre_seq, "post_seq": post_seq, "timestamp_ns": timestamp_ns,
                  "proposal_id": proposal_id, "action_index": action_index, "status": status,
                  "metadata": _mapping({} if metadata is None else metadata, "transition metadata")}
        _validate_transition(record, self._observations, self._proposals, proposed, executed, self.path)
        index = len(self._transitions)
        record["proposed_action"] = self._save(f"transition-{index}-proposed", proposed)
        record["executed_action"] = None if executed is None else self._save(f"transition-{index}-executed", executed)
        self._append(record)
        self._transitions.append(record)
        return index

    def append_event(self, *, event_type: str, payload: Mapping, timestamp_ns: int) -> int:
        """Preserve errors, rejections, stop receipts and other non-action facts.

        Invalid policy responses belong here, with raw text or an explicitly
        encoded byte payload, rather than being coerced into a valid proposal.
        JSON NaN/Infinity remain forbidden; preserve their raw spelling as text.
        Include the source clock domain in payload when timestamps are remote.
        """
        self._check_open()
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a nonempty string")
        record = {"type": "event", "event_id": len(self._events), "event_type": event_type,
                  "timestamp_ns": _integer(timestamp_ns, "event timestamp"),
                  "payload": _mapping(payload, "event payload")}
        self._append(record)
        self._events.append(record)
        return record["event_id"]

    def finalize(self, *, status: str = "completed", native_outcome: Mapping,
                 reason: str | None = None) -> dict:
        self._check_open()
        outcome = _json(native_outcome)
        if status not in {"completed", "aborted"}:
            raise ValueError("final status must be completed or aborted")
        if not isinstance(outcome, dict) or "success" not in outcome or not (outcome["success"] is None or isinstance(outcome["success"], bool)):
            raise ValueError("native_outcome requires success=true/false/null")
        if outcome["success"] is not None and not outcome.get("provenance"):
            raise ValueError("known native outcome requires provenance")
        if status == "aborted" and not reason:
            raise ValueError("aborted episodes require a reason")
        checksums = {str(path.relative_to(self.path)): _sha(path) for path in sorted(self.path.rglob("*"))
                     if path.is_file() and path.name not in {"manifest.json", "manifest.sha256"}}
        self._manifest.update(status=status, native_outcome=outcome, reason=reason,
                              finalized_timestamp_ns=time.time_ns(),
                              counts={"observations": len(self._observations), "proposals": len(self._proposals),
                                      "transitions": len(self._transitions), "events": len(self._events)}, checksums=checksums)
        _atomic(self.path / "manifest.json", _dump(self._manifest))
        _atomic(self.path / "manifest.sha256", (_sha(self.path / "manifest.json") + "\n").encode())
        self._closed = True
        return validate_episode(self.path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if not self._closed:
            try:
                self.finalize(status="aborted", native_outcome={"success": None},
                              reason=f"{exc_type.__name__}: {exc}" if exc else "writer closed without native completion")
            except Exception as archive_error:
                if exc is None:
                    raise
                # Preserve the triggering failure if storage itself is unavailable.
                exc.add_note(f"Episode finalization also failed: {archive_error}")
        return False


def load_array(root: str | Path, descriptor: Mapping) -> np.ndarray:
    """Read a verified-in-root non-pickle array descriptor."""
    root = Path(root).resolve()
    relative = descriptor["path"]
    if not isinstance(relative, str) or not relative.startswith("arrays/") or ".." in Path(relative).parts:
        raise ValueError("unsafe array path")
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("array path escapes archive")
    value = np.load(path, allow_pickle=False)
    if value.dtype.str != descriptor["dtype"] or list(value.shape) != descriptor["shape"]:
        raise ValueError("array descriptor disagrees with stored dtype/shape")
    return value


def _validate_proposal(payload, actions, metadata, observations):
    if payload.get("episode_id") != metadata["episode_id"]:
        raise ValueError("proposal episode identity mismatch")
    if _integer(payload.get("observation_seq"), "observation_seq") not in observations:
        raise ValueError("proposal references missing observation")
    if payload.get("action_space_id") != metadata["action_space"]["id"]:
        raise ValueError("proposal action space mismatch")
    epoch = _integer(payload.get("epoch"), "epoch")
    _integer(payload.get("chunk_seq"), "chunk_seq")
    if "epoch" in metadata["reset"] and epoch != metadata["reset"]["epoch"]:
        raise ValueError("proposal reset epoch mismatch")
    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("proposal requires model_id")
    if metadata["model"].get("id", model_id) != model_id:
        raise ValueError("proposal model identity mismatch")
    deadline = payload.get("deadline_monotonic_s")
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("proposal requires positive finite monotonic deadline")
    prefix = _integer(payload.get("execute_prefix"), "execute_prefix")
    if not 0 < prefix <= len(actions):
        raise ValueError("execute_prefix outside proposed horizon")


def _validate_transition(record, observations, proposals, proposed, executed, root):
    pre, post = record["pre_seq"], record["post_seq"]
    if pre not in observations or (post is not None and (post not in observations or post <= pre)):
        raise ValueError("transition requires existing ordered pre/post observations")
    timestamp = _integer(record["timestamp_ns"], "transition timestamp")
    if timestamp < observations[pre]["timestamp_ns"] or (post is not None and timestamp > observations[post]["timestamp_ns"]):
        raise ValueError("transition timestamp must be between pre/post capture")
    status = record["status"]
    if status not in {"executed", "rejected", "aborted", "execution_uncertain"}:
        raise ValueError("unknown transition status")
    if status == "executed" and (executed is None or post is None):
        raise ValueError("executed transition requires executed action and post observation")
    if status == "rejected" and executed is not None:
        raise ValueError("rejected transition cannot claim executed action")
    if executed is not None and not np.array_equal(proposed, executed) and not record["metadata"].get("action_transform"):
        raise ValueError("changed executed action requires explicit action_transform")
    proposal_id = record["proposal_id"]
    if proposal_id is not None:
        _integer(proposal_id, "proposal_id")
        if proposal_id >= len(proposals):
            raise ValueError("unknown proposal_id")
        proposal = proposals[proposal_id]
        index = _integer(record["action_index"], "action_index")
        if proposal["proposal"]["observation_seq"] > pre:
            raise ValueError("proposal references an observation after transition")
        actions = load_array(root, proposal["actions"])
        if index >= len(actions) or not np.array_equal(proposed, actions[index]):
            raise ValueError("transition differs from the referenced proposed action")
        if executed is not None and index >= proposal["proposal"]["execute_prefix"]:
            raise ValueError("executed action exceeds the permitted prefix")


def validate_episode(path: str | Path, *, allow_incomplete: bool = False) -> dict:
    """Validate checksums, payloads, synchronization, provenance, and references.

    Raises ValueError (or filesystem/JSON error) on corruption. An interrupted
    archive is never implicitly treated as a completed or training episode.
    """
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported trajectory schema")
    metadata = _metadata(manifest["metadata"])
    status = manifest.get("status")
    if status == "in_progress":
        if not allow_incomplete:
            raise ValueError("incomplete episode; explicit recovery is required")
    elif status not in {"completed", "aborted"}:
        raise ValueError("invalid archive status")
    else:
        if (root / "manifest.sha256").read_text().strip() != _sha(root / "manifest.json"):
            raise ValueError("manifest checksum mismatch")
        actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
                  and p.name not in {"manifest.json", "manifest.sha256"}}
        if actual != set(manifest["checksums"]):
            raise ValueError("archive file inventory mismatch")
        for relative, digest in manifest["checksums"].items():
            payload = root / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts or payload.is_symlink():
                raise ValueError("unsafe checksum path")
            if not payload.resolve().is_relative_to(root.resolve()) or _sha(payload) != digest:
                raise ValueError(f"checksum mismatch: {relative}")
    observations, proposals, transitions, events = {}, [], [], []
    referenced = {"records.jsonl"}
    def read(descriptor):
        referenced.add(descriptor["path"])
        return load_array(root, descriptor)
    dimension = metadata["action_space"]["dimension"]
    for line in (root / "records.jsonl").read_text().splitlines():
        record = json.loads(line)
        kind = record["type"]
        if kind == "observation":
            seq = _integer(record["observation_seq"], "observation_seq")
            stamp = _integer(record["timestamp_ns"], "timestamp_ns")
            if observations:
                previous = next(reversed(observations.values()))
                if seq <= previous["observation_seq"] or stamp < previous["timestamp_ns"]:
                    raise ValueError("unordered observations")
                if record["sim_time_s"] is not None and previous["sim_time_s"] is not None and record["sim_time_s"] < previous["sim_time_s"]:
                    raise ValueError("simulation time moved backwards")
            sim_time = record["sim_time_s"]
            if sim_time is not None and (not isinstance(sim_time, (float, int)) or isinstance(sim_time, bool) or not math.isfinite(sim_time) or sim_time < 0):
                raise ValueError("invalid simulation time")
            _array(read(record["state"]), "state", (dimension,))
            if set(record["cameras"]) != set(CAMERAS) or set(record["camera_timestamps_ns"]) != set(CAMERAS):
                raise ValueError("camera inventory mismatch")
            stamps = [_integer(t, "camera timestamp") for t in record["camera_timestamps_ns"].values()]
            if max([stamp, *stamps]) - min([stamp, *stamps]) > metadata["max_camera_skew_ns"]:
                raise ValueError("camera synchronization mismatch")
            for descriptor in record["cameras"].values():
                rgb = read(descriptor)
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape) <= 0:
                    raise ValueError("invalid RGB payload")
            for descriptor in record["extra_state"].values():
                _array(read(descriptor), "extra_state")
            observations[seq] = record
        elif kind == "proposal":
            if record["proposal_id"] != len(proposals):
                raise ValueError("proposal sequence mismatch")
            payload = record["proposal"]
            actions = _array(read(record["actions"]), "actions")
            if actions.ndim != 2 or actions.shape[1] != dimension or not len(actions):
                raise ValueError("invalid proposal shape")
            _validate_proposal(payload, actions, metadata, observations)
            proposals.append(record)
        elif kind == "transition":
            if record["transition_id"] != len(transitions):
                raise ValueError("transition sequence mismatch")
            proposed = _array(read(record["proposed_action"]), "proposed", (dimension,))
            executed = None if record["executed_action"] is None else _array(read(record["executed_action"]), "executed", (dimension,))
            _validate_transition(record, observations, proposals, proposed, executed, root)
            transitions.append(record)
        elif kind == "event":
            if record["event_id"] != len(events) or not isinstance(record["event_type"], str) or not record["event_type"].strip():
                raise ValueError("invalid event identity/type")
            _integer(record["timestamp_ns"], "event timestamp")
            _mapping(record["payload"], "event payload")
            events.append(record)
        else:
            raise ValueError("unknown record type")
    counts = {"observations": len(observations), "proposals": len(proposals), "transitions": len(transitions), "events": len(events)}
    if status != "in_progress":
        manifest_counts = dict(manifest["counts"])
        # The first v1 pilot predates optional event records. Absence means zero,
        # never permission to ignore event records found in the archive.
        manifest_counts.setdefault("events", 0)
        if counts != manifest_counts or referenced != set(manifest["checksums"]):
            raise ValueError("counts or array reference inventory mismatch")
        outcome = manifest["native_outcome"]
        if not isinstance(outcome, dict) or "success" not in outcome or not (outcome["success"] is None or isinstance(outcome["success"], bool)):
            raise ValueError("invalid native outcome")
        if outcome["success"] is not None and not outcome.get("provenance"):
            raise ValueError("native outcome lacks provenance")
        if status == "aborted" and not manifest.get("reason"):
            raise ValueError("aborted episode lacks reason")
    return {"schema_version": SCHEMA_VERSION, "status": status, "counts": counts,
            "episode_id": metadata["episode_id"], "training_eligible": metadata["training_eligible"],
            "native_outcome": manifest["native_outcome"], "openwam_loader_validated": False}
