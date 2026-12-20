"""The official OpenWAM policy server for LIBERO, as the direct condition runs it.

    python -m oeh_eval.libero_openwam --openwam-root R [--server-sha256 H] -- <official server flags>

imports `openwam.deploy.server` the way `scripts/deploy.py` does, checks that it is
the frozen file, and calls its unmodified `main`. The only hook wraps
`build_server_from_config` to report the arguments it is handed (and to refuse,
before any weight is loaded, when they differ from the campaign). The OEH server
(`oeh_policy.libero_server`) builds its official server through the same function
with the same flags, so the two reports are directly comparable.
"""

from __future__ import annotations

from typing import Any, Mapping

# The server entry every benchmark runs moved to the bench.adapter common layer (plugin protocol R1.3); re-exported so
# `python -m oeh_eval.libero_openwam` and every old import keep working, byte for byte.
from .bench_common.openwam_server import import_official_server, install_report, main  # noqa: F401

# Flags the official LIBERO/LIBERO-Plus scheduler passes to every managed server
# (`benchmarks/libero*/scheduler.py::_server_command` defaults at XPolicyLab fa431ec).
OFFICIAL_SERVER_FLAGS = {"denoise_steps": 10, "denoise_mode": "sync",
                         "inference_mode": "sync", "inference_horizon": 10}


def server_argv(*, deploy_config: str, ckpt_dir: str, ckpt_name: str, device: str,
                flags: Mapping[str, Any], host: str, port: Any) -> list[str]:
    """The official `_server_command` argument list, from frozen values."""
    if set(flags) != set(OFFICIAL_SERVER_FLAGS):
        raise ValueError(f"official server flags must be exactly {sorted(OFFICIAL_SERVER_FLAGS)}")
    argv = ["--config", str(deploy_config), "--ckpt-dir", str(ckpt_dir), "--ckpt-name", str(ckpt_name),
            "--device", str(device), "--host", str(host), "--port", str(port)]
    for key in OFFICIAL_SERVER_FLAGS:
        argv.extend(["--" + key.replace("_", "-"), str(flags[key])])
    return argv


if __name__ == "__main__":
    main()
