"""The frozen OpenWAM WebSocket policy server, as every benchmark's server entry runs it.

    python -m oeh_eval.<benchmark>_server --openwam-root R [--server-sha256 H] -- <openwam.deploy.server flags>

`main` imports `openwam.deploy.server` the way `scripts/deploy.py` does, checks that it is the frozen file, and calls
its unmodified `main`; the only hook (`install_report`) reports what `build_server_from_config` is handed and refuses,
before any weight is loaded, when that differs from the campaign. `SERVER_DEFAULTS` and `deploy_device` say what that
server runs with when the official flow passes no inference flag.

Moved unchanged from `oeh_eval.libero_openwam` (`import_official_server`, `install_report`, `main`) and
`oeh_eval.robotwin` (`SERVER_DEFAULTS`, `deploy_device`); both re-export them.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import re
import sys
from typing import Any, Callable

from .. import runtime_config
from ..record import sha_file

# `main`'s --help text: oeh_eval.libero_openwam's module docstring, kept byte for byte, so every server entry
# (libero_openwam and the five <benchmark>_server modules) prints what it printed before the move.
DESCRIPTION = """The official OpenWAM policy server for LIBERO, as the direct condition runs it.

    python -m oeh_eval.libero_openwam --openwam-root R [--server-sha256 H] -- <official server flags>

imports `openwam.deploy.server` the way `scripts/deploy.py` does, checks that it is
the frozen file, and calls its unmodified `main`. The only hook wraps
`build_server_from_config` to report the arguments it is handed (and to refuse,
before any weight is loaded, when they differ from the campaign). The OEH server
(`oeh_policy.libero_server`) builds its official server through the same function
with the same flags, so the two reports are directly comparable.
"""

# `openwam.deploy.server._build_argparser` at fa431ec, minus the path/transport flags: the official RoboTwin
# flow (`bash scripts/deploy.sh <ckpt_dir>`) passes none of these, so the deploy.yaml values stand.
SERVER_DEFAULTS = {"denoise_steps": None, "denoise_mode": None, "lead_modality": None, "variance_shift_alpha": None,
                   "linear_offset": None, "compile_enabled": None, "inference_mode": None,
                   "inference_horizon": None, "inference_delay_steps": None, "overrides": []}


def deploy_device(text: str) -> str:
    """`openwam.deploy.server.main`'s device without `--device`: deploy.yaml's top-level `device`, else cuda."""
    match = re.search(r"""(?m)^device:[ \t]*["']?([^"'\s#]+)["']?[ \t]*(?:#.*)?$""", text)
    return match[1] if match else "cuda"


def import_official_server(openwam_root: Path, expected_sha256: str | None) -> Any:
    root = openwam_root.resolve()
    # scripts/deploy.py: repo root, then third_party, both ahead of site-packages.
    for path in (root, root / "third_party"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    module = importlib.import_module("openwam.deploy.server")
    actual = Path(module.__file__).resolve()
    if actual != (root / "openwam/deploy/server.py").resolve():
        raise RuntimeError(f"openwam.deploy.server imported from {actual}, not the frozen source {root}")
    if expected_sha256 and sha_file(actual) != expected_sha256:
        raise RuntimeError("openwam/deploy/server.py differs from the frozen source")
    return module


def install_report(module: Any, argv: list[str],
                   on_built: Callable[[Any], None] | None = None) -> None:
    """Report `build_server_from_config`'s exact arguments before the official build runs."""
    parsed = vars(module._build_argparser().parse_args(argv))
    original = module.build_server_from_config

    def build(cfg: Any, ckpt_dir: Any, device: Any = "cuda", ckpt_name: Any = None) -> Any:
        runtime_config.report_openwam_server(argv, parsed, cfg, ckpt_dir=ckpt_dir, device=device,
                                             ckpt_name=ckpt_name)
        server = original(cfg=cfg, ckpt_dir=ckpt_dir, device=device, ckpt_name=ckpt_name)
        if on_built is not None:
            on_built(server)
        return server

    module.build_server_from_config = build


def main(argv: list[str] | None = None) -> None:
    from .argv import split_argv
    own, official = split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--openwam-root", type=Path, required=True)
    parser.add_argument("--server-sha256")
    args = parser.parse_args(own)
    module = import_official_server(args.openwam_root, args.server_sha256)
    install_report(module, official)
    module.main(official)
