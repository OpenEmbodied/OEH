"""Run the pinned OpenWAM `benchmarks/<libero|libero-plus>/single_eval.py` with evidence hooks.

The official `main` parses its CLI and merges `policy_config.yml`; the official
`run_eval` owns seeding, reset, init state, settling, stepping, termination and
`native-results/results.json`. Three module attributes are wrapped, nothing else:

- `run_eval`: reports the merged config it was called with (before any simulator
  import or seeding) and refuses to start when it differs from the campaign;
- `OpenWAMLiberoPolicy`: the official class, constructed with the condition's
  transport as its `_client` (the class's own injection point);
- `_make_env_with_randomization_retries`: the official env, wrapped for step evidence.

Nothing here imports `libero`, `torch` or draws from any RNG, so LIBERO-Plus's
`official_global` seeding sees the same RNG sequence as an unwrapped run.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

from . import runtime_config
# Shared by every wrapper of an official program (the OpenWAM server entry, RoboCasa GR1's client): moved to the
# bench.adapter common layer (plugin protocol R1.3), re-exported here for the old import path.
from .bench_common.argv import split_argv  # noqa: F401

# Benchmark id -> pinned OpenWAM benchmarks/<folder>; LIBERO-Pro runs the LIBERO loop on its perturbed suites.
FOLDERS = {"libero": "libero", "libero_plus": "libero-plus", "libero_pro": "libero"}


def folder(benchmark: str) -> str:
    if benchmark not in FOLDERS:
        raise ValueError(f"LIBERO benchmark id must be one of {sorted(FOLDERS)}, got {benchmark!r}")
    return FOLDERS[benchmark]


def load_runner(openwam_root: Path, benchmark: str) -> Any:
    root = openwam_root.resolve()
    path = root / "benchmarks" / folder(benchmark) / "single_eval.py"
    expected = path.parent / "openwam2libero_interface.py"
    # `python single_eval.py` puts its own directory first on sys.path; so do we. Both
    # benchmark folders ship a module of this name: never reuse the other one's.
    if str(path.parent) in sys.path:
        sys.path.remove(str(path.parent))
    sys.path.insert(0, str(path.parent))
    cached = sys.modules.get("openwam2libero_interface")
    if cached is not None and Path(getattr(cached, "__file__", "") or "").resolve() != expected:
        del sys.modules["openwam2libero_interface"]
    spec = importlib.util.spec_from_file_location(f"oeh_official_{benchmark}_single_eval", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the pinned official loop: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    interface = sys.modules[module.OpenWAMLiberoPolicy.__module__]
    if Path(interface.__file__).resolve() != expected:
        raise RuntimeError(f"official client imported from {interface.__file__}, not {expected}")
    return module


def resolved(runner: Any, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """What the official helpers make of `cfg`, computed with those same helpers."""
    try:
        start, stop = runner._resolve_trial_range(cfg)
        suite = str(cfg.get("suite", "libero_spatial"))
        return {"trial_start": start, "trial_stop": stop,
                "max_steps": runner._resolve_max_steps(cfg, suite)}
    except (TypeError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run(openwam_root: Path, benchmark: str, argv: Sequence[str], *,
        make_client: Callable[[Mapping[str, Any], Any], Any],
        wrap_env: Callable[[Any], Any]) -> int:
    """Call the official `main(argv)`; return its status. `make_client(kwargs, interface)`."""
    argv = [str(item) for item in argv]
    runner = load_runner(openwam_root, benchmark)
    interface = sys.modules[runner.OpenWAMLiberoPolicy.__module__]
    official_policy = runner.OpenWAMLiberoPolicy
    official_env = runner._make_env_with_randomization_retries
    official_run = runner.run_eval

    def run_eval(cfg: dict) -> int:
        runtime_config.report_single_eval(benchmark, argv, cfg, resolved(runner, cfg))
        return official_run(cfg)

    def make_env(task: Any, cfg: dict, *args: Any, **kwargs: Any) -> Any:
        return wrap_env(official_env(task, cfg, *args, **kwargs))

    def make_policy(*args: Any, **kwargs: Any) -> Any:
        if "_client" in kwargs:
            raise RuntimeError("the official loop already injected a policy client")
        return official_policy(*args, _client=make_client(kwargs, interface), **kwargs)

    runner.run_eval = run_eval
    runner._make_env_with_randomization_retries = make_env
    runner.OpenWAMLiberoPolicy = make_policy
    return runner.main(argv)
