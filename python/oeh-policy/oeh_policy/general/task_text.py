"""The general profile's task text: the task's official detailed description, and nothing else.

``review.task_text`` names where it comes from:

``{"source": "observation"}``
    ``obs["extra_info"]["detailed_instruction"]`` of the episode's first observation (the official interface). An
    environment that gives none ends the episode's review before its first decision: there is no fallback text.
``{"source": "shim", "detailed_instruction": text, "shim": {...}}``
    for a simulator tree that predates the field: the evaluation side (oeh_eval.general_shim, at compile time) wrote
    the same official text into this case's configuration, with where and when it was taken. When the observation
    carries the field too, the observation's text is used and a difference is recorded.

The policy process never gets the task's name: the evaluation side resolves the name to the text. The base policy is
not affected: it gets the environment's own short ``instruction``, as in every other mode.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib

from .observation import DESCRIPTION_MAX, detailed_instruction

SOURCES = ("observation", "shim")
SHIM_KEYS = {"schema", "repository", "commit", "commit_date", "retrieved", "table_sha256"}


def validate(value) -> dict:
    if not isinstance(value, Mapping) or value.get("source") not in SOURCES:
        raise ValueError(f"review.task_text takes source, one of {list(SOURCES)}")
    if value["source"] == "observation":
        if set(value) != {"source"}:
            raise ValueError('review.task_text {"source": "observation"} takes nothing else')
        return {"source": "observation"}
    if set(value) != {"source", "detailed_instruction", "shim"}:
        raise ValueError('review.task_text {"source": "shim"} takes detailed_instruction and shim, written at compile time')
    text, shim = value["detailed_instruction"], value["shim"]
    if not isinstance(text, str) or not text.strip() or len(text) > DESCRIPTION_MAX:
        raise ValueError("review.task_text.detailed_instruction must be the official text")
    if not isinstance(shim, Mapping) or set(shim) != SHIM_KEYS or not all(isinstance(v, str) and v for v in shim.values()):
        raise ValueError(f"review.task_text.shim takes exactly {sorted(SHIM_KEYS)}: where and when the text was taken")
    return {"source": "shim", "detailed_instruction": text, "shim": dict(shim)}


def resolve(cfg: Mapping, observation) -> dict:
    """The description for this episode: ``{"text", "origin", "sha256"}`` plus ``"differs_from_shim"`` when both exist."""
    block = cfg["review"]["task_text"]
    observed = detailed_instruction(observation or {})
    shim = block.get("detailed_instruction")
    text, origin = (observed, "observation") if observed is not None else (shim, "shim")
    if text is None:
        raise ValueError("the general profile needs the official detailed description: the observation carries no "
                         "extra_info.detailed_instruction and review.task_text holds no shim text")
    out = {"text": text, "origin": origin, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    if observed is not None and shim is not None:
        out["differs_from_shim"] = observed != shim
    return out
