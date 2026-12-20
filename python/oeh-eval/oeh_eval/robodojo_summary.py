"""RoboDojo-native campaign aggregation; the benchmark remains the scorekeeper."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

from .record import validate_record
from .report import campaign_report


def run_official_summary(config_root: Path, campaign_root: Path) -> Path:
    """Run RoboDojo's own aggregator against a view containing this campaign only."""
    campaign_report(campaign_root)  # Also enforces sealed-campaign completion.
    native_root = (config_root / "eval_result/RoboDojo").resolve()
    view = campaign_root / "official-view"
    view.mkdir(exist_ok=True)
    for path in (campaign_root / "attempts").iterdir():
        if not (path / "seal.json").is_file():
            continue
        record = validate_record(path)
        seal = record["seal"]
        source_value = seal["native_outcome"].get("evidence_path")
        if not source_value or not seal["native_outcome"]["valid"]:
            continue
        source = Path(source_value)
        try:
            relative = source.parent.resolve().relative_to(native_root)
        except ValueError as exc:
            raise ValueError("native result outside RoboDojo result root") from exc
        parts = relative.parts
        if len(parts) < 5:
            raise ValueError("unexpected native result layout")
        # The native summarizer groups by path policy name. Fast and slow
        # share one adapter, so their campaign-only views use condition names.
        condition = record["manifest"]["condition"]["id"]
        target = view / parts[0] / condition / Path(*parts[2:])
        target.mkdir(parents=True, exist_ok=True)
        for item in source.parent.iterdir():
            if item.is_file() and not (target / item.name).exists():
                (target / item.name).symlink_to(item)
    script = config_root / "scripts/internal/summarize_result.py"
    env = {**os.environ, "ROBODOJO_EVAL_ROOT": str(view)}
    process = subprocess.run(["python3", str(script)], cwd=config_root, env=env,
                             text=True, capture_output=True, timeout=120, check=False)
    (campaign_root / "official-summarizer.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    if process.returncode != 0:
        raise RuntimeError(f"RoboDojo summarizer exited {process.returncode}")
    campaign_report(campaign_root)
    return view / "_summary.md"
