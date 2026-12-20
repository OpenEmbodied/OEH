"""Fail before the episode when the configured slow brain cannot run (reviewer m5).

For the ``codex_exec`` wire the login directory named by the provider's ``env`` must exist and the provider's
``program`` must be the pinned Codex on PATH. The login directory itself is never opened.

For the ``claude_code_exec`` wire the variable named by the provider's ``env`` must hold the subscription token
(``claude setup-token``) and the provider's ``program`` must be Claude Code on PATH. The token is never read here
beyond checking that it is set.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess

# plan §4 and ops/pod/pins.env PIN_CODEX (41_codex.sh checks the same string).
CODEX_VERSION = "0.155.1"


def _providers(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError:
        import yaml  # providers/default.yaml; PyYAML is an OpenWAM dependency of the policy env
        data = yaml.safe_load(text)
    providers = (data or {}).get("providers")
    return providers if isinstance(providers, dict) else {}


def check(brain: dict) -> dict:
    """Raise RuntimeError naming what is missing; otherwise return what was checked."""
    provider = brain["provider"]
    declared = _providers(Path(brain["providers"])).get(provider)
    if not isinstance(declared, dict):
        raise RuntimeError(f"brain provider {provider!r} is not declared in {brain['providers']}")
    if declared.get("api_mode") == "claude_code_exec":
        return _claude_code(provider, declared)
    if declared.get("api_mode") != "codex_exec":
        return {"provider": provider, "api_mode": declared.get("api_mode")}
    variable = declared.get("env") or ""
    home = os.environ.get(variable)
    if not home or not Path(home).is_dir():
        raise RuntimeError(f"{variable or 'the codex provider env'} must name an existing Codex login directory")
    program = declared.get("program") or "codex"
    path = shutil.which(program)
    if path is None:
        raise RuntimeError(f"codex program {program!r} is not on PATH")
    try:
        version = subprocess.run([path, "--version"], stdin=subprocess.DEVNULL, capture_output=True,
                                 text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"{program} --version failed: {exc}") from None
    if not re.search(rf"(?<![\d.]){re.escape(CODEX_VERSION)}(?![\d.])", version):
        raise RuntimeError(f"{program} reports {version!r}, not the pinned Codex {CODEX_VERSION}")
    return {"provider": provider, "api_mode": "codex_exec", "program": path, "version": version,
            "login_env": variable}


def _claude_code(provider: str, declared: dict) -> dict:
    variable = declared.get("env") or ""
    if not os.environ.get(variable):
        raise RuntimeError(f"{variable or 'the claude provider env'} must hold a Claude subscription token "
                           "(run `claude setup-token`)")
    program = declared.get("program") or "claude"
    path = shutil.which(program)
    if path is None:
        raise RuntimeError(f"claude program {program!r} is not on PATH")
    try:
        version = subprocess.run([path, "--version"], stdin=subprocess.DEVNULL, capture_output=True,
                                 text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"{program} --version failed: {exc}") from None
    if "Claude Code" not in version:
        raise RuntimeError(f"{program} reports {version!r}, not Claude Code")
    return {"provider": provider, "api_mode": "claude_code_exec", "program": path, "version": version,
            "login_env": variable}
