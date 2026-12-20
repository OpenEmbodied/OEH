"""Driver-gated Vulkan compatibility for Isaac Sim 5.1 on NVIDIA driver 595 (ops/vulkan-compat/README.md).

Isaac Sim 5.1.0 crashes at renderer start (librtx.scenedb / carb.scenerenderer-rtx, runner exit 139) on NVIDIA's 595
driver branch, which reports ``VkPhysicalDeviceMaintenance3Properties.maxMemoryAllocationSize`` as UINT64_MAX. A
process-local Khronos Vulkan Profiles layer that reports 4 GiB - 2 MiB instead lets the same simulator start and render
(validated on L40S + 595.91.07, 2026-10-20: an 800-step stack_bowls episode with three cameras). The wrapper that
applies it is a pinned copy of RoboDawn's ``vulkan_driver_compat.py`` in ops/vulkan-compat/robodawn.

This module only decides whether to prefix the simulator command with that wrapper, and says why:

    OEH_VULKAN_COMPAT=auto | off                default auto
    OEH_VULKAN_COMPAT_WRAPPER=<path>            default: the copy in this checkout
    OEH_VULKAN_COMPAT_SHA256=<sha256>           default: WRAPPER_PIN (set both or neither)

With ``auto`` the command is wrapped only when every GPU nvidia-smi reports runs a 595.x driver; on any other host the
launch is unchanged. The wrapper itself is the second gate: it activates the layer only when the Vulkan probe shows the
affected UINT64_MAX limit on every GPU, checks that the override changed nothing but that property, and prints one line
to the runner log when it did. The decision (active or not, and why) is recorded with each attempt's run_started event.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

MODE = "OEH_VULKAN_COMPAT"
WRAPPER = "OEH_VULKAN_COMPAT_WRAPPER"
WRAPPER_SHA256 = "OEH_VULKAN_COMPAT_SHA256"
MODES = ("auto", "off")
DEFAULT_MODE = "auto"
AFFECTED_DRIVER_MAJOR = 595
# RoboDawn ba60d5845857 scripts/robodojo/compat/vulkan_driver_compat.py, copied verbatim (ops/vulkan-compat/README.md).
DEFAULT_WRAPPER = (Path(__file__).resolve().parents[1] / "ops" / "vulkan-compat" / "robodawn" / "scripts" / "robodojo"
                   / "compat" / "vulkan_driver_compat.py")
WRAPPER_PIN = "0d0dc55aad61ab63ee2b8ac541ea05f905d69389728547dd125fd60e565d2529"
PROBE_PIN = "6bacccf6e20bd7046a8d4f612730063efb2a47b8e00d591d620334afb9ebeae0"
# What the wrapper prints when it activated the layer (vulkan_driver_compat.py main()).
ACTIVE_MARKER = "[vulkan_compat] NVIDIA 595 allocation limit"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared_marker(wrapper: Path) -> Path:
    """The file ``vulkan_driver_compat.py --prepare`` writes last; the wrapper keeps its cache at parents[3]."""
    return wrapper.resolve().parents[3] / ".cache" / "robodojo-vulkan" / "package_info.json"


def _driver_majors(live: Mapping[str, Any]) -> list[int] | None:
    """Every GPU's driver major version from compute.live_gpu(), or None when nvidia-smi could not be read."""
    if live.get("error"):
        return None
    versions = [gpu.get("driver_version") for gpu in live.get("gpus") or []] or [live.get("driver_version")]
    majors = []
    for version in versions:
        try:
            majors.append(int(str(version).split(".")[0]))
        except (TypeError, ValueError):
            return None
    return majors or None


def decide(environment: Mapping[str, str], live: Mapping[str, Any]) -> dict[str, Any]:
    """Whether the simulator command is to be wrapped, with the reason and the wrapper's identity.

    Returns {"mode", "wrap": bool, "reason", and unless off "wrapper", "wrapper_sha256", "driver_majors"}; raises
    ValueError on a malformed setting (unknown mode, only one of wrapper/sha256 set) and, on a 595 host, on a wrapper that
    is missing, differs from its pin or was never prepared, which the adapter reports as a preflight issue: a 595 attempt
    never runs the known crashing start."""
    mode = environment.get(MODE) or DEFAULT_MODE
    if mode not in MODES:
        raise ValueError(f"{MODE} must be one of {list(MODES)}, not {mode!r}")
    if mode == "off":
        return {"mode": mode, "wrap": False, "reason": f"{MODE}=off"}
    wrapper, pinned = environment.get(WRAPPER, ""), environment.get(WRAPPER_SHA256, "")
    if bool(wrapper) != bool(pinned):
        raise ValueError(f"set both {WRAPPER} and {WRAPPER_SHA256}, or neither (the checkout's pinned copy)")
    wrapper, pinned = wrapper or str(DEFAULT_WRAPPER), pinned or WRAPPER_PIN
    record: dict[str, Any] = {"mode": mode, "wrapper": wrapper, "wrapper_sha256": pinned}
    majors = _driver_majors(live)
    record["driver_majors"] = majors
    if majors is None:  # no nvidia-smi (a CPU host, a test): nothing to wrap; a 595 GPU host always reports
        return {**record, "wrap": False, "reason": f"driver unreadable: {live.get('error') or 'no version reported'}"}
    if any(major != AFFECTED_DRIVER_MAJOR for major in majors):
        return {**record, "wrap": False, "reason": f"driver {sorted(set(majors))} is not the affected {AFFECTED_DRIVER_MAJOR}.x"}
    path = Path(wrapper)
    if not path.is_file():
        raise ValueError(f"driver {AFFECTED_DRIVER_MAJOR}: Vulkan compatibility wrapper missing: {wrapper}")
    actual = _sha256(path)
    if actual != pinned:
        raise ValueError(f"driver {AFFECTED_DRIVER_MAJOR}: wrapper {wrapper} has sha256 {actual}, pinned {pinned}")
    if path.resolve() == DEFAULT_WRAPPER.resolve():
        probe = path.with_name("vulkan_probe.py")
        if not probe.is_file() or _sha256(probe) != PROBE_PIN:
            raise ValueError(f"driver {AFFECTED_DRIVER_MAJOR}: pinned Vulkan probe missing or changed: {probe}")
        record["probe_sha256"] = PROBE_PIN
    if not prepared_marker(path).is_file():
        raise ValueError(f"driver {AFFECTED_DRIVER_MAJOR}: Vulkan layer not prepared; run "
                         f"`python3 {wrapper} --prepare` (ops/pod/00_system.sh does on a 595 host)")
    return {**record, "wrap": True, "reason": f"driver {AFFECTED_DRIVER_MAJOR}.x on every GPU"}


def wrap(command: Sequence[str], decision: Mapping[str, Any], *, gpu_index: int = 0,
         python: str | None = None) -> list[str]:
    """The command to launch: unchanged unless the decision says wrap, else run through the wrapper, which execs it
    with the layer's environment (inherited by every process the command starts)."""
    if not decision.get("wrap"):
        return list(command)
    return [python or sys.executable, decision["wrapper"], "--isaac51", "--gpu-index", str(gpu_index), "--",
            *command]
