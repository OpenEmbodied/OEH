"""Explicit benchmark adapter selection from the frozen campaign config."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import re
from typing import Iterator, Mapping

from .contracts import CampaignAdapterConfig


def adapter_class(name: object, cfg: Mapping | None = None) -> type:
    """The campaign adapter a frozen config names, through its bench row (oeh_eval.plugins; exact id: configs are emitted
    with registered names, never an alias). Given the config, its row must be on for it."""
    from . import plugins
    return plugins.adapter(name, cfg)


def load_config(path: Path) -> CampaignAdapterConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return adapter_class(data.get("adapter", data.get("benchmark")), data).load(path)


def official_summary(path: Path):
    """The post hoc official summarizer of the benchmark a frozen config names, through its bench row
    (`official_summary(config, campaign)`, an optional member: RoboDojo's), or None when the row has none."""
    from . import plugins
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return plugins.official_summary(plugins.named(data))


def launch_environment(path: Path) -> dict[str, str]:
    """Variables the config freezes for every launch (hashed with the config, so part of the campaign identity)."""
    value = json.loads(Path(path).read_text(encoding="utf-8")).get("launch_environment") or {}
    if not isinstance(value, dict) or any(not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                                          or not isinstance(item, str) for key, item in value.items()):
        raise ValueError(f"{path}: launch_environment must map variable names to strings")
    return value


@contextlib.contextmanager
def applied(environment: Mapping[str, str]) -> Iterator[None]:
    """Export the frozen launch variables to this process (and so to every runner it starts), each in place of the
    operator's: a lock starts on its own. PYTHONPATH included, so a lock that misses a package fails here, not only
    on a machine whose shell happens to lack it (decoupling charter §9.9: the plugin host is written into the lock by
    matrix_emit, never merged in at launch)."""
    saved = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
