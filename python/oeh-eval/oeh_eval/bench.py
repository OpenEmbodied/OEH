"""``oeh-eval bench``: the benchmark registry from the command line (list, show, env, check).

One command for every benchmark: what is registered (``list``, ``show``), how a benchmark's simulator environment is
built (``env``; ``--create`` builds a uv-managed one) and whether the OEH boundary imports in an environment
(``check``). A campaign itself still runs with ``oeh-eval study`` or ``oeh-eval matrix``.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from .benchmarks import POLICY_ENV, REGISTRY, Benchmark, Environment, get

REPO = Path(__file__).resolve().parents[3]
ENVS = Path(__file__).resolve().parents[1] / "ops" / "envs"
POD = Path(__file__).resolve().parents[1] / "ops" / "pod"
PACKAGES = ("oeh-eval", "oeh-policy", "oeh-sdk", "oeh-vla")
DEFAULT_CAMPAIGN_ROOT = "/workspace/oeh-campaign"  # ops/pod/env.sh's OEH_CAMPAIGN_ROOT


def campaign_root(value: str | None) -> Path:
    return Path(value or os.environ.get("OEH_CAMPAIGN_ROOT") or DEFAULT_CAMPAIGN_ROOT)


def environment(benchmark: Benchmark, which: str) -> Environment:
    return POLICY_ENV if which == "policy" else benchmark.sim_env


def interpreter(env: Environment, root: Path) -> Path:
    return root / env.path / "bin" / "python"


def describe(benchmark: Benchmark, root: Path) -> dict:
    data = dataclasses.asdict(benchmark)
    data["pins"] = dict(benchmark.pins)
    data["sim_env"]["interpreter"] = str(interpreter(benchmark.sim_env, root))
    data["policy_env"] = {**dataclasses.asdict(POLICY_ENV), "interpreter": str(interpreter(POLICY_ENV, root))}
    return data


def env_commands(env: Environment, root: Path, uv: str = "uv") -> list[list[str]]:
    """The commands that build a uv-managed environment from its pinned requirement set."""
    if env.manager != "uv":
        raise ValueError(f"{env.path} is built by ops/pod/{env.installer} ({env.manager}), not by oeh-eval")
    prefix = root / env.path
    return [[uv, "venv", "--python", env.python, str(prefix)],
            [uv, "pip", "install", "--python", str(prefix / "bin" / "python"), "-r", str(ENVS / env.requirements)]]


def check_imports(env: Environment, python: Path) -> dict:
    """Import the environment's OEH boundary modules in its own interpreter, with the OEH packages on its path."""
    path = os.pathsep.join(str(REPO / "python" / name) for name in PACKAGES)
    code = ("import importlib, json, sys\nfound = {}\nfor name in sys.argv[1:]:\n"
            "    try:\n        importlib.import_module(name)\n        found[name] = 'ok'\n"
            "    except Exception as exc:\n        found[name] = f'{type(exc).__name__}: {exc}'[:300]\n"
            "print(json.dumps(found))\n")
    result = subprocess.run([str(python), "-c", code, *env.boundary_modules], capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": path}, timeout=300)
    if result.returncode:
        return {"python": str(python), "ok": False, "error": (result.stderr or result.stdout)[-800:]}
    found = json.loads(result.stdout.strip().splitlines()[-1])
    return {"python": str(python), "ok": all(value == "ok" for value in found.values()), "modules": found}


def table() -> str:
    rows = [("benchmark", "title", "embodiment", "action space", "adapter", "review", "sim env")]
    for name, item in REGISTRY.items():
        rows.append((name, item.title, item.embodiment, item.action_space, item.status,
                     "yes" if item.review else "no", f"{item.sim_env.manager}: {item.sim_env.path}"))
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows)


def add_parser(sub) -> None:
    bench = sub.add_parser("bench", help="the benchmark registry: list, show, env, check")
    actions = bench.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="every registered benchmark")
    for name, text in (("show", "one benchmark's registry entry (JSON)"),
                       ("env", "how its environment is built; --create builds a uv-managed one"),
                       ("check", "import the OEH boundary modules in its environment's interpreter")):
        action = actions.add_parser(name, help=text)
        action.add_argument("benchmark")
        action.add_argument("--campaign-root", help="default: $OEH_CAMPAIGN_ROOT or /workspace/oeh-campaign")
        if name in ("env", "check"):
            action.add_argument("--which", choices=("sim", "policy"), default="sim",
                                help="the simulator environment (default) or the OpenWAM/OEH policy environment")
        if name == "env":
            action.add_argument("--create", action="store_true", help="run the uv commands (uv-managed only)")
            action.add_argument("--uv", default="uv", help="the uv program (default: uv on PATH)")
        if name == "check":
            action.add_argument("--python", type=Path, help="this interpreter instead of the environment's")


def main(args) -> int:
    try:
        if args.action == "list":
            print(table())
            return 0
        benchmark = get(args.benchmark)
        root = campaign_root(args.campaign_root)
        if args.action == "show":
            print(json.dumps(describe(benchmark, root), indent=2))
            return 0
        env = environment(benchmark, args.which)
        if args.action == "env":
            if env.manager != "uv":
                print(f"{benchmark.name} {args.which} environment: {env.manager} at {root / env.path} "
                      f"(python {env.python}), built by {POD / env.installer} after `source {POD / 'env.sh'}`")
                return 0
            commands = env_commands(env, root, args.uv)
            for command in commands:
                print(shlex.join(command))
            if args.create:
                if shutil.which(args.uv) is None:
                    raise ValueError(f"{args.uv} not found; install uv (https://docs.astral.sh/uv/) first")
                for command in commands:
                    subprocess.run(command, check=True)
            return 0
        result = check_imports(env, args.python or interpreter(env, root))
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"oeh-eval bench {args.action}: {exc}", file=sys.stderr)
        return 1
