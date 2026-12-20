"""Strict, dependency-free ARX X5 action packets. No admission or safety claim.

The vector is [left joints 1..6, left opening, right joints 1..6, right opening].
Joint positions are radians; openings are continuous 0=closed, 1=open. Joint slot
numbers mean the order reported by the pinned robot adapter, not URDF names.
Limits must be supplied by the actual robot configuration, never inferred here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

ACTION_DIM = 14
MAX_CHUNK_LENGTH = 50
ACTION_SCHEMA_VERSION = "arx_x5_joint14_v1"
ACTION_ORDER = tuple(
    name
    for side in ("left", "right")
    for name in (*[f"{side}_arm_joint_{i}" for i in range(1, 7)], f"{side}_gripper_opening")
)
ACTION_UNITS = ("radian",) * 6 + ("normalized_opening",) + ("radian",) * 6 + ("normalized_opening",)


class ContractError(ValueError):
    """Invalid packet or robot contract, with an attributable reason code."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError("schema", f"{name} must be a nonempty string")
    return value


def integer(value: object, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ContractError("schema", f"{name} must be an integer >= {minimum}")
    return value


def finite(value: object, name: str) -> int | float:
    # Do not coerce, round, normalize, or clamp policy values.
    if type(value) not in (int, float):
        raise ContractError("nonfinite", f"{name} must be a finite JSON number")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ContractError("nonfinite", f"{name} must be finite")
    return value


def identity_hash(value: object, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ContractError("schema", f"{name} must be sha256:<64 lowercase hex digits>")
    return value


def _keys(value: Mapping[str, Any], expected: set[str], name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ContractError("schema", f"{name} must contain exactly {sorted(expected)}")


def _vector(value: object, name: str) -> None:
    if type(value) is not tuple or len(value) != ACTION_DIM:
        raise ContractError("shape", f"{name} must be an immutable 14-value tuple")
    for index, item in enumerate(value):
        finite(item, f"{name}[{index}]")


@dataclass(frozen=True)
class ActionSpace:
    """Robot-sourced position limits; changing any field changes the identity.

    ``limits_source`` should identify an archived robot config/URDF and hash.
    Recording a source string is provenance, not verification of those limits.
    """

    lower: tuple[int | float, ...]
    upper: tuple[int | float, ...]
    limits_source: str
    schema_version: str = ACTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _vector(self.lower, "lower")
        _vector(self.upper, "upper")
        label(self.limits_source, "limits_source")
        if self.schema_version != ACTION_SCHEMA_VERSION:
            raise ContractError("action_space", "unsupported action schema")
        for i, (low, high) in enumerate(zip(self.lower, self.upper)):
            if low >= high:
                raise ContractError("range", f"invalid limits for {ACTION_ORDER[i]}")
        for index in (6, 13):
            if not 0 <= self.lower[index] < self.upper[index] <= 1:
                raise ContractError("range", "gripper limits must lie in normalized [0, 1]")

    @property
    def action_space_id(self) -> str:
        body = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(body.encode()).hexdigest()

    def validate_actions(self, actions: tuple[tuple[int | float, ...], ...]) -> None:
        for step, row in enumerate(actions):
            _vector(row, f"actions[{step}]")
            for i, value in enumerate(row):
                if not self.lower[i] <= value <= self.upper[i]:
                    raise ContractError("range", f"actions[{step}][{i}] outside robot limits")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "order": list(ACTION_ORDER),
            "units": list(ACTION_UNITS),
            "lower": list(self.lower),
            "upper": list(self.upper),
            "limits_source": self.limits_source,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ActionSpace:
        _keys(value, {"schema_version", "order", "units", "lower", "upper", "limits_source"}, "action space")
        if value["order"] != list(ACTION_ORDER) or value["units"] != list(ACTION_UNITS):
            raise ContractError("action_space", "joint order or units mismatch")
        if type(value["lower"]) is not list or type(value["upper"]) is not list:
            raise ContractError("shape", "limits must be JSON arrays")
        return cls(tuple(value["lower"]), tuple(value["upper"]), value["limits_source"], value["schema_version"])


@dataclass(frozen=True)
class ActionChunk:
    """Single-use policy proposal bound to an executor's current observation.

    ``deadline_monotonic_s`` belongs to the receiving executor's clock domain.
    A remote worker's timestamp is NOT interchangeable. The trusted receiver must
    bind replies to its original request/observation deadline before constructing
    a packet; assigning a fresh TTL to a stale inference reply is not valid.
    ``model_id`` hashes the archived checkpoint/config/normalizer identity.
    """

    episode_id: str
    epoch: int
    observation_seq: int
    chunk_seq: int
    action_space_id: str
    model_id: str
    deadline_monotonic_s: float
    actions: tuple[tuple[int | float, ...], ...]
    execute_prefix: int

    def __post_init__(self) -> None:
        label(self.episode_id, "episode_id")
        for name in ("epoch", "observation_seq", "chunk_seq"):
            integer(getattr(self, name), name)
        identity_hash(self.action_space_id, "action_space_id")
        identity_hash(self.model_id, "model_id")
        if finite(self.deadline_monotonic_s, "deadline_monotonic_s") <= 0:
            raise ContractError("deadline", "deadline must be positive")
        if type(self.actions) is not tuple or not 1 <= len(self.actions) <= MAX_CHUNK_LENGTH:
            raise ContractError("shape", "chunk must contain 1..50 immutable action rows")
        for i, row in enumerate(self.actions):
            _vector(row, f"actions[{i}]")
        integer(self.execute_prefix, "execute_prefix", 1)
        if self.execute_prefix > len(self.actions):
            raise ContractError("prefix", "execute_prefix must be <= chunk length <= 50")

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "epoch": self.epoch,
            "observation_seq": self.observation_seq,
            "chunk_seq": self.chunk_seq,
            "action_space_id": self.action_space_id,
            "model_id": self.model_id,
            "deadline_monotonic_s": self.deadline_monotonic_s,
            "actions": [list(row) for row in self.actions],
            "execute_prefix": self.execute_prefix,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ActionChunk:
        expected = {"episode_id", "epoch", "observation_seq", "chunk_seq", "action_space_id", "model_id",
                    "deadline_monotonic_s", "actions", "execute_prefix"}
        _keys(value, expected, "action chunk")
        rows = value["actions"]
        if type(rows) is not list or any(type(row) is not list for row in rows):
            raise ContractError("shape", "actions must be a JSON array of arrays")
        return cls(**{**value, "actions": tuple(tuple(row) for row in rows)})


def action_chunk_json_schema() -> dict[str, Any]:
    """Wire shape only; runtime binding, finite numbers and robot ranges are local checks."""
    properties: dict[str, Any] = {
        "episode_id": {"type": "string", "minLength": 1},
        **{name: {"type": "integer", "minimum": 0} for name in ("epoch", "observation_seq", "chunk_seq")},
        **{name: {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"}
           for name in ("action_space_id", "model_id")},
        "deadline_monotonic_s": {"type": "number", "exclusiveMinimum": 0},
        "actions": {"type": "array", "minItems": 1, "maxItems": MAX_CHUNK_LENGTH,
                    "items": {"type": "array", "minItems": ACTION_DIM, "maxItems": ACTION_DIM,
                              "items": {"type": "number"}}},
        "execute_prefix": {"type": "integer", "minimum": 1, "maximum": MAX_CHUNK_LENGTH},
    }
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}
