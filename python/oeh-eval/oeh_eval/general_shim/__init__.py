"""A stand-in for ``obs["extra_info"]["detailed_instruction"]`` on a simulator tree that predates the field.

TEMPORARY: delete this package, its table and ``review.task_text.source: shim`` once the simulator tree in use emits
the field (RoboDojo main from fbfbbcb, 2026-11-16). Until then the evaluation side, at compile time, copies the task's
official detailed description from the table into the case's policy configuration (``review.task_text``). The
benchmark's Agent Track rule lets the task's identity decide which official description is supplied, and nothing
else; this module does exactly that and is the only place where a task's name meets the general profile.

The table (``official_detailed_instructions.json``) is made by ops/campaigns/general-trunk/build_description_shim.py
from the official repository at one commit: each text is the string literal the task's own
``gen_detailed_instruction`` returns, character for character. The table records the repository, the commit and the
date it was read. A text with a ``<placeholder>`` the environment fills at reset cannot be reproduced here and is
refused.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

TABLE = Path(__file__).with_name("official_detailed_instructions.json")
SCHEMA = "oeh.general.description-shim.v1"


def load(path: Path = TABLE) -> dict:
    raw = path.read_bytes()
    table = json.loads(raw)
    if table.get("schema") != SCHEMA:
        raise ValueError(f"{path.name} is not a {SCHEMA} table")
    for task, entry in table["tasks"].items():
        if hashlib.sha256(entry["detailed_instruction"].encode("utf-8")).hexdigest() != entry["sha256"]:
            raise ValueError(f"{path.name}: the text of {task} differs from its recorded sha256")
    table["table_sha256"] = hashlib.sha256(raw).hexdigest()
    return table


def lookup(task: str, table: dict | None = None) -> str:
    """The official detailed description of ``task``, verbatim. KeyError for an unknown task; ValueError for one whose
    text the environment completes at reset."""
    table = table or load()
    entry = table["tasks"][task]
    if entry["placeholders"]:
        raise ValueError(f"the detailed description of {task} has placeholders {entry['placeholders']} that only the "
                         "environment fills: this task needs a simulator tree that emits the field")
    return entry["detailed_instruction"]


def resolve_task_text(block, task: str) -> dict:
    """``review.task_text`` of one case's policy configuration, from the spec's block and the case's task."""
    if not isinstance(block, dict) or block.get("source") not in ("observation", "shim"):
        raise ValueError('review.task_text takes {"source": "observation"} or {"source": "shim"}')
    if block["source"] == "observation":
        return {"source": "observation"}
    table = load()
    source = table["source"]
    return {"source": "shim", "detailed_instruction": lookup(task, table),
            "shim": {"schema": SCHEMA, "repository": source["repository"], "commit": source["commit"],
                     "commit_date": source["commit_date"], "retrieved": source["retrieved"],
                     "table_sha256": table["table_sha256"]}}
