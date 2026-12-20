"""The compute an attempt actually runs on, read live from nvidia-smi (harness audit 2026-10-02, COMP-1 and COMP-2).

The matrix lock declares a GPU model and driver, and ops/pod/00_system.sh writes the pod's record once at setup. Both
are declarations: a pod moved to another host, or a record copied between pods, would run a case on compute nobody
observed. ``live_gpu()`` asks the driver at the moment of the call; the matrix compares it before running a case and
each attempt keeps it in its execution event, where the tables compare it with the declared compute.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any, Mapping

# The query ops/pod/00_system.sh records (matrix_emit.parse_gpu reads its rows), plus each GPU's UUID.
QUERY = ("nvidia-smi", "--query-gpu=name,driver_version,memory.total,uuid", "--format=csv,noheader")
TIMEOUT_SECONDS = 20
# A matrix spec's defaults.compute.driver_version may be "any": its cases run on any driver of their GPU model, and
# each attempt still records the driver it ran on (user, 2026-10-08: the formal round's continuation; on LIBERO-Pro
# 25 of 25 attempts run on 580.159.04 and 580.126.20 started from the same initial image and 13 of 13 direct attempts
# proposed the same actions at every step).
ANY_DRIVER = "any"
# A runner bound to one GPU of a multi-GPU pod (`matrix run --gpu k`, docs/robodojo-multigpu/README.md) exports k here
# for the attempts it starts; the lock's policy_gpu/env_gpu stay the single-GPU defaults. Only the adapters that read
# it (matrix.GPU_BINDING) may run under a bound runner.
RUNNER_GPU_ENV = "OEH_EVAL_RUNNER_GPU"


def same_compute(declared_gpu: Any, declared_driver: Any, gpu: Any, driver: Any) -> bool:
    """Whether a host's GPU model and driver satisfy a declared pair; a declared driver of ``any`` takes every driver."""
    return gpu == declared_gpu and (declared_driver == ANY_DRIVER or driver == declared_driver)


def runner_gpu() -> int | None:
    """The physical GPU this runner is bound to, or None for a runner that uses the condition's own indices."""
    value = os.environ.get(RUNNER_GPU_ENV, "")
    if not value:
        return None
    if not value.isdigit():
        raise ValueError(f"{RUNNER_GPU_ENV} must be a GPU index, got {value!r}")
    return int(value)


def bound(compute: Mapping[str, Any]) -> dict[str, Any]:
    """The condition's compute as this runner runs it: bound to GPU k, the simulator runs on k, and so does the
    policy (its own server, or the shared service of GPU k); a pool's service is leased wherever it runs."""
    gpu = runner_gpu()
    return dict(compute) if gpu is None else {**compute, "policy_gpu": gpu, "env_gpu": gpu}


def live_gpu() -> dict[str, Any]:
    """{"gpu_model", "driver_version", "gpus": [{name, driver_version, memory, uuid}]} from nvidia-smi now, or
    {"error": why} when it cannot be asked (no nvidia-smi on this host, a hung driver, unreadable output). A host
    whose GPUs differ in model or driver reports gpu_model and driver_version None and lists them all."""
    if shutil.which(QUERY[0]) is None:
        return {"error": "nvidia-smi not found on this host"}
    try:
        result = subprocess.run(QUERY, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"nvidia-smi failed: {type(exc).__name__}: {exc}"}
    if result.returncode != 0:
        return {"error": f"nvidia-smi exited {result.returncode}: {result.stderr.strip()[:300]}"}
    return parse_live(result.stdout)


def parse_live(text: str) -> dict[str, Any]:
    gpus = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if not line.strip():
            continue
        if len(fields) < 2 or not fields[0] or not fields[1]:
            return {"error": f"unreadable nvidia-smi row: {line.strip()[:200]!r}"}
        gpus.append({"name": fields[0], "driver_version": fields[1],
                     "memory": fields[2] if len(fields) > 2 else None, "uuid": fields[3] if len(fields) > 3 else None})
    if not gpus:
        return {"error": "nvidia-smi listed no GPU"}
    kinds = {(gpu["name"], gpu["driver_version"]) for gpu in gpus}
    gpu_model, driver = kinds.pop() if len(kinds) == 1 else (None, None)
    return {"gpu_model": gpu_model, "driver_version": driver, "gpus": gpus}


def compute_check(declared: Any, observed: Any) -> str:
    """How an attempt's observed compute relates to the compute its condition declared: ``matched``, ``differs``
    or ``not_observed`` (no live reading: an attempt sealed before this field, or a host without nvidia-smi)."""
    if not isinstance(observed, dict) or observed.get("error") or not observed.get("gpu_model"):
        return "not_observed"
    declared = declared if isinstance(declared, dict) else {}
    # The runner's host: the simulator's GPU (the policy's too, unless a remote service serves it).
    want = (declared.get("gpu_model") or declared.get("env_gpu_model") or declared.get("policy_gpu_model"),
            declared.get("driver_version"))
    if None in want:
        return "not_observed"
    return "matched" if same_compute(*want, observed["gpu_model"], observed["driver_version"]) else "differs"
