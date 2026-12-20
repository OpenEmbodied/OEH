"""Frozen task panel: which cases a campaign may run, chosen before any result."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping

from .benchmarks import names
from .record import sha_file

SCHEMA = "oeh.eval.task_panel.v1"
BENCHMARKS = names()  # the benchmark registry (oeh_eval.benchmarks), in registration order


@dataclass(frozen=True)
class PanelCase:
    panel_path: Path
    panel_sha256: str
    benchmark: str
    case: Mapping[str, Any]
    complete: bool

    @property
    def case_id(self) -> str:
        return self.case["case_id"]


def load_case(reference: Any, benchmark: str) -> PanelCase:
    """Resolve a campaign's `task_panel` reference to one frozen case."""
    if not isinstance(reference, Mapping) or set(reference) != {"path", "sha256", "case_id"}:
        raise ValueError("task_panel must name path, sha256 and case_id")
    path = Path(reference["path"]).expanduser().resolve()
    if not re.fullmatch(r"[0-9a-f]{64}", str(reference["sha256"])):
        raise ValueError("task_panel sha256 must be a 64-character hex digest")
    actual = sha_file(path)
    if actual != reference["sha256"]:
        raise ValueError("task panel changed after it was frozen")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"expected {SCHEMA} task panel")
    benchmarks = data.get("benchmarks")
    # A panel covers any non-empty set of the known benchmarks (panel60 is RoboDojo only). Requiring all four made
    # one-benchmark panels copy the other three verbatim (ledger item PANEL4). `complete` still holds every episode
    # until each benchmark the panel covers is frozen.
    if not isinstance(benchmarks, Mapping) or not benchmarks or not set(benchmarks) <= set(BENCHMARKS):
        raise ValueError(f"task panel must cover a non-empty subset of {list(BENCHMARKS)}")
    if benchmark not in benchmarks:
        raise ValueError(f"task panel does not cover {benchmark}")
    entry = benchmarks[benchmark]
    cases = entry.get("cases") or []
    matches = [case for case in cases if case.get("case_id") == reference["case_id"]]
    if len(matches) != 1:
        raise ValueError(f"task panel has no unique {benchmark} case {reference['case_id']}")
    complete = all(item.get("status") == "frozen" and item.get("cases") for item in benchmarks.values())
    return PanelCase(path, actual, benchmark, matches[0], complete)
