"""The general profile's developer prompt: the files of ``teacher/general``, in one order, for every task.

No file is chosen by task, benchmark task family or schedule, and no text is added from a task context file, a notes
store or a recipe. The first packet's opening-plan instruction is part of SKILL.md ("Plan"), so it is the same text
for every task too.
"""
from __future__ import annotations

from pathlib import Path

from ..contracts import digest

DIRECTORY = Path(__file__).resolve().parents[1] / "teacher" / "general"
FILES = ("SKILL.md", "gate_prompt.md", "teacher_context.md", "judgement.md", "program.md")
HEADINGS = {"gate_prompt.md": "# Outcome / intent gate\n\n"}


def text() -> str:
    return "\n\n".join(HEADINGS.get(name, "") + (DIRECTORY / name).read_text(encoding="utf-8").strip() for name in FILES) + "\n"


def identity(tool: dict) -> dict:
    return {"profile": "general", "files": {name: digest((DIRECTORY / name).read_text(encoding="utf-8")) for name in FILES},
            "prompt_sha256": digest(text()), "tool_sha256": digest(tool)}
