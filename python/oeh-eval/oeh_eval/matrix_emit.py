"""Per-benchmark campaign emitters for the matrix compiler, and the pod identities they read.

An emitter turns (spec benchmark block, frozen panel case, pod state) into one campaign
config in exactly the schema its adapter's ``load`` accepts, plus the frozen OEH policy
configs its OEH conditions name. Nothing is typed by hand: every identity comes from a
file the pod recorded, and every file read is hashed into the lock.

Every registered benchmark's ``bench.adapter`` Provider declares the compile surface
(``oeh_eval.plugins`` COMPILE_SURFACE: RoboDojo's ``oeh_eval.robodojo_provider``, RoboTwin's
``oeh_eval.robotwin_provider``, the LIBERO family's ``oeh_eval.libero_provider``, RoboCasa365's
``oeh_eval.robocasa365_provider``, RoboCasa GR1's ``oeh_eval.robocasa_gr1_provider``, VLABench's
``oeh_eval.vlabench_provider``, EBench's ``oeh_eval.ebench_provider``): the compiler asks its row
through ``emitter_for``, ``block_keys``, ``spec_check_for`` and ``freezer_for``, and imports none of
its modules. Such a Provider's compile part imports from here only the names in ``EMIT_KIT``. The
tables ``EMITTERS`` (adapter -> emitter), ``FREEZERS`` (policy schema -> oeh-policy freezer),
``REQUIRED`` and ``OPTIONAL`` are empty since RoboDojo's compile part left them (B8); they stay as
the extension point for an emitter written ahead of its row, with ``PROVISIONAL`` (emitters written
against loaders that are still being replaced; ``matrix run`` refuses them by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
from typing import Any, Callable, Mapping

from .codex_quota import CODEX_HOME_ENV, THRESHOLD_FIELD as QUOTA_FIELD
from .record import sha_file

ROLES = ("direct", "oeh_fast", "oeh_hybrid", "oeh_review", "oeh_hybrid_v4")
# OEH hybrid v4 runs the review mode with the teacher as slow brain (review.schedule on_stall, oeh_policy.takeover).
MODES = {"oeh_fast": "fast", "oeh_hybrid": "hybrid", "oeh_review": "review", "oeh_hybrid_v4": "review"}
TEACHER_ROLES = ("oeh_review", "oeh_hybrid_v4")
# The frozen config's file name per case where a role shares its mode with another (both review-mode roles).
FROZEN_NAMES = {"oeh_hybrid_v4": "hybrid_v4"}
ESCALATION_FIELDS = ("review_period_s", "cooldown_s", "stall_window_s", "stall_min_travel_m",
                     "stall_gripper_reversals")
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
# ops/pod/00_system.sh records each pod's GPU under state/hosts/<hostname>/ (nvidia-smi.txt, pod.txt): several
# pods mount one volume, and the compute identity belongs to the pod that runs a case.
HOSTS = "hosts"
NVIDIA_SMI = "nvidia-smi.txt"
# The emit kit: what a bench row's compile part (a bench.adapter Provider's emitter, oeh_eval.plugins COMPILE_SURFACE)
# may import from this module, all public. The vocabulary every emitter shares (the context, the result, the error, the
# policy freeze and its dispatch, the case knobs) and the helpers several benchmarks' emitters use, promoted from private
# names when the second Provider (B3, the LIBERO family, after RoboTwin) needed the same ones. HEX40, the 40-hex form the
# pod state records a commit or a download revision in (this module's own pin check, RoboCasa365's and EBench's
# checkpoint revisions), joined with B4 (RoboCasa365): the emitters check a revision against the form the pod state is
# checked against, not a copy of it. The Consumer's dispatch (emitter_for, block_keys, spec_check_for, freezer_for) and
# its tables are not in it.
EMIT_KIT = ("CLIENT_MARGIN_SECONDS", "ESCALATION_FIELDS", "FROZEN_NAMES", "HEX40", "MODES", "TEACHER_ROLES",
            "CompileError", "EmitContext", "Emitted", "campaign_launch_environment", "case_settings",
            "check_first_decision", "checked_pins", "compute_identity", "condition_comparisons", "declared_roles",
            "freeze_policy", "freeze_subprocess", "hybrid_model_entry", "knob_source", "model_call_seconds",
            "openwam_chunk_rows", "pinned_yaml", "review_model_entry", "spec_decision_seconds")


class CompileError(ValueError):
    """The matrix cannot be compiled into final configs; nothing may run from it."""


def _norm_package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def freeze_versions(text: str) -> dict[str, str]:
    """``pip freeze`` lines as {normalized name: version, direct URL or editable source}."""
    versions: dict[str, str] = {}
    for line in (item.strip() for item in text.splitlines()):
        if not line or line.startswith("#"):
            continue
        if line.startswith("-e "):
            match = re.search(r"#egg=([A-Za-z0-9_.\-]+)", line)
            if match:
                versions[_norm_package(match.group(1))] = "editable " + line[3:].split("#egg=")[0].strip()
            continue
        match = re.match(r"([A-Za-z0-9_.\-]+)\s*(===|==|@)\s*(.+)$", line)
        if match:
            value = match.group(3).strip()
            versions[_norm_package(match.group(1))] = value if match.group(2) != "@" else "@ " + value
    return versions


def host_directory(state: Path | str, hostname: str | None = None) -> Path:
    """``<state>/hosts/<hostname>/``, the record 00_system writes on each pod (default: this host)."""
    return Path(state).expanduser().resolve() / HOSTS / (hostname or socket.gethostname())


def parse_gpu(text: str, where: str) -> tuple[str, str]:
    """(GPU model, driver) from ``nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader``."""
    rows = [[item.strip() for item in line.split(",")] for line in text.splitlines() if line.strip()]
    if not rows or any(len(row) < 2 or not row[0] or not row[1] for row in rows):
        raise ValueError(f"{where} must hold `name, driver_version, memory` rows")
    if len({(row[0], row[1]) for row in rows}) != 1:
        raise ValueError(f"{where}: the host's GPUs differ in model or driver")
    return rows[0][0], rows[0][1]


class PodState:
    """Identities the pod recorded (``state/``, observed checkpoint manifests); reads are hashed.

    The GPU and driver come from one host's record, ``host`` (default ``<state>/hosts/<this hostname>``):
    the compute identity of the pod the compiled cases are meant to run on.
    """

    def __init__(self, directory: Path, host: Path | None = None):
        self.directory = Path(directory).expanduser().resolve()
        if not self.directory.is_dir():
            raise CompileError(f"pod state directory not found: {self.directory}")
        self.host = Path(host).expanduser().resolve() if host else host_directory(self.directory)
        self.sources: dict[str, str] = {}
        self.identity = self.json(self.directory / "oeh-identity.json")

    def read(self, path: Path | str) -> bytes:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise CompileError(f"pod-recorded file missing: {path}")
        data = path.read_bytes()
        self.sources[str(path)] = hashlib.sha256(data).hexdigest()
        return data

    def json(self, path: Path | str) -> Any:
        try:
            return json.loads(self.read(path))
        except json.JSONDecodeError as exc:
            raise CompileError(f"{path}: not JSON ({exc})") from exc

    def file_sha(self, path: Path | str) -> str:
        self.read(path)
        return self.sources[str(Path(path).expanduser().resolve())]

    def gpu(self) -> tuple[str, str]:
        path = self.host / NVIDIA_SMI
        if not path.is_file():
            raise CompileError(f"{path} missing: run ops/pod/00_system.sh on the pod that will run these cases, "
                               f"or pass --host-state {self.directory / HOSTS}/<that pod's hostname>")
        try:
            return parse_gpu(self.read(path).decode(), str(path))  # hashed into the lock's sources
        except ValueError as exc:
            raise CompileError(str(exc)) from None

    def host_record(self) -> dict[str, Any]:
        """The compute host the lock records: its GPU model and driver, and the pod.txt it recorded beside them
        (pod.txt holds a boot time, so it is described here, never locked as a source)."""
        gpu, driver = self.gpu()
        smi = self.host / NVIDIA_SMI
        record: dict[str, Any] = {"host_state": str(self.host), "hostname": self.host.name, "nvidia_smi": str(smi),
                                  "nvidia_smi_sha256": self.file_sha(smi), "gpu_model": gpu,
                                  "driver_version": driver}
        pod = self.host / "pod.txt"
        if pod.is_file():
            record["pod"] = dict(line.split("=", 1) for line in pod.read_text(encoding="utf-8").splitlines() if "=" in line)
        return record

    def env_identity(self, freeze: str) -> str:
        return "pip-freeze-sha256:" + self.file_sha(self.directory / freeze)

    def simulator_version(self, freeze: str, simulator: Mapping[str, Any]) -> str:
        versions = freeze_versions(self.read(self.directory / freeze).decode())
        missing = [name for name in simulator["packages"] if _norm_package(name) not in versions]
        if missing:
            raise CompileError(f"state/{freeze} lists no {missing}; the simulator identity cannot be frozen")
        return f"{simulator['label']} (" + ", ".join(
            f"{name} {versions[_norm_package(name)]}" for name in simulator["packages"]) + ")"

    def head(self, key: str) -> str:
        entry = self.identity.get(key)
        head = entry.get("head") if isinstance(entry, Mapping) else None
        if not isinstance(head, str) or not HEX40.fullmatch(head):
            raise CompileError(f"oeh-identity.json records no git head for {key}")
        return head

    def root(self, key: str) -> Path:
        entry = self.identity.get(key)
        if not isinstance(entry, Mapping) or not entry.get("root"):
            raise CompileError(f"oeh-identity.json records no root for {key}")
        return Path(entry["root"])

    def checkpoint(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """The observed download manifest, cross-checked against oeh-identity.json and the spec pin."""
        name = spec["name"]
        embedded = (self.identity.get("checkpoints") or {}).get(name)
        if not isinstance(embedded, Mapping) or not embedded.get("local_dir"):
            raise CompileError(f"oeh-identity.json records no checkpoint {name}")
        local = Path(embedded["local_dir"])
        observed = self.json(local.with_name(local.name + ".observed.json"))
        if observed != embedded:
            raise CompileError(f"oeh-identity.json and {local.name}.observed.json disagree; re-run 35_openwam")
        if Path(spec["dir"]).expanduser().resolve() != local.expanduser().resolve():
            raise CompileError(f"checkpoint dir {spec['dir']} is not the observed download {local}")
        if spec.get("revision") and observed.get("revision") != spec["revision"]:
            raise CompileError(f"{name} was downloaded at {observed.get('revision')}, pinned {spec['revision']}")
        for key in ("checkpoint_sha256", "normalization_sha256"):
            if not isinstance(observed.get(key), str) or not HEX64.fullmatch(observed[key]):
                raise CompileError(f"{name}.observed.json has no {key}")
        return dict(observed)

    def kernel(self) -> Path:
        entry = self.identity.get("kernel") or {}
        path = Path(entry.get("path", ""))
        if not path.is_file() or self.file_sha(path) != entry.get("sha256"):
            raise CompileError(f"OEH kernel {path} differs from oeh-identity.json; rebuild state (35_openwam)")
        return path


@dataclass
class Emitted:
    config: dict[str, Any]
    campaign_task: str
    seeds: list[int]
    condition_roles: dict[str, str]
    policy_configs: dict[str, dict[str, Any]] = field(default_factory=dict)
    unfrozen: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    pins: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class EmitContext:
    spec: Mapping[str, Any]
    benchmark: str
    block: Mapping[str, Any]
    state: PodState
    panel_path: Path
    panel_sha256: str
    out: Path
    reference: Path | None = None

    def case_dir(self, case_id: str) -> Path:
        return self.out / "policy" / self.benchmark / case_id

    def condition(self, role: str) -> Mapping[str, Any]:
        return next(item for item in self.spec["conditions"] if item["role"] == role)


def tracked_diff(root: Path | str) -> dict[str, Any]:
    """The checkout's tracked edits against HEAD (staged or not; untracked files are not read): the sha256 of
    ``git diff --binary HEAD`` and the paths it touches. A clean tree hashes the empty diff. A pin is a HEAD and this
    diff together, so an edit to a tracked file (e.g. RoboDojo's ``task/RoboDojo/config/_task.yml``) moves the pin
    (ledger PIN-DIFF); a deliberate patch, such as OpenWAM's LIBERO-Plus compatibility patch, is locked as it stands.
    A submodule counts by its commit only: its own edits belong to its own pin."""
    command = ["git", "-C", str(root), "-c", "core.quotePath=false", "diff", "--no-ext-diff", "--no-textconv",
               "--ignore-submodules=dirty", "--binary", "HEAD"]
    diff = subprocess.run(command, capture_output=True, check=False)
    names = subprocess.run(command[:-2] + ["--name-only", "HEAD"], capture_output=True, text=True, check=False)
    if diff.returncode != 0 or names.returncode != 0:
        raise CompileError(f"git diff HEAD fails in {root}: "
                           f"{(diff.stderr or b'').decode(errors='replace').strip() or names.stderr.strip()}")
    return {"diff_sha256": hashlib.sha256(diff.stdout).hexdigest(), "dirty": names.stdout.splitlines()}


def checked_pins(ctx: EmitContext) -> dict[str, dict[str, Any]]:
    """The recorded and the live checkout must both be at the plan's pin; the lock re-checks them, tracked edits
    included."""
    pins = {}
    for key, pin in (ctx.block.get("pins") or {}).items():
        if ctx.state.head(key) != pin:
            raise CompileError(f"oeh-identity.json records {key} at {ctx.state.head(key)}, pinned {pin}")
        root = ctx.state.root(key)
        process = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                 check=False)
        if process.returncode != 0 or process.stdout.strip() != pin:
            raise CompileError(f"{key} checkout {root} is at {process.stdout.strip() or 'no git head'}, pinned {pin}")
        pins[key] = {"root": str(root), "head": pin, **tracked_diff(root)}
    return pins


def case_settings(ctx: EmitContext, case: Mapping[str, Any]) -> dict[str, Any]:
    """The spec's per-case knobs: the benchmark default, then `case_overrides.<case_id>`."""
    values = {key: ctx.block[key] for key in CASE_KNOBS if ctx.block.get(key) is not None}
    values.update((ctx.block.get("case_overrides") or {}).get(case["case_id"]) or {})
    return values


def knob_source(ctx: EmitContext, case: Mapping[str, Any], knob: str) -> str:
    """Where a case's knob value was set in the spec."""
    if knob in ((ctx.block.get("case_overrides") or {}).get(case["case_id"]) or {}):
        return f"matrix spec benchmarks.{ctx.benchmark}.case_overrides.{case['case_id']}.{knob}"
    return f"matrix spec benchmarks.{ctx.benchmark}.{knob}"


def spec_decision_seconds(ctx: EmitContext) -> int | float:
    return ctx.block.get("decision_seconds", ctx.spec["defaults"]["decision_seconds"])


def compute_identity(ctx: EmitContext) -> dict[str, Any]:
    gpu, driver = ctx.state.gpu()
    return {"policy_gpu_model": gpu, "env_gpu_model": gpu, "driver_version": driver,
            "simulator_version": ctx.state.simulator_version(ctx.block["sim_freeze"], ctx.block["simulator"]),
            "policy_env_identity": ctx.state.env_identity(ctx.block["policy_freeze"]),
            "sim_env_identity": ctx.state.env_identity(ctx.block["sim_freeze"]),
            **ctx.spec["defaults"]["compute"]}


def declared_roles(spec: Mapping[str, Any]) -> list[str]:
    """The condition roles the spec declares, in the canonical order (direct always; the OEH ones optional)."""
    declared = {item["role"] for item in spec["conditions"]}
    return [role for role in ROLES if role in declared]


def condition_comparisons(ctx: EmitContext, ids: Mapping[str, str]) -> list[dict[str, Any]]:
    items = ctx.block.get("comparisons") or ctx.spec["comparisons"]
    undeclared = sorted({side for item in items for side in (item["left"], item["right"])} - set(ids))
    if undeclared:
        raise CompileError(f"comparisons name condition roles the spec does not declare: {undeclared}")
    return [{"id": item["id"], "left": ids[item["left"]], "right": ids[item["right"]],
             "match_on": list(item["match_on"]), "require_equal": list(item.get("require_equal", []))}
            for item in items]


def hybrid_model_entry(ctx: EmitContext, model: Mapping[str, Any]) -> dict[str, Any]:
    brain = ctx.spec["brain"]
    return {**model, "model_id": f"{model['model_id']} with Codex through OEH", "gpt_model_id": brain["model"],
            "gpt_provider": f"{brain['provider']} {brain['codex_version']} (codex exec, reasoning "
                            f"{brain['reasoning_effort']})",
            "gpt_inputs": list(ctx.block["gpt_inputs"]), "usage_source": brain["usage_source"],
            # The campaign's Codex quota gate (codex_quota) refuses to start an episode above this weekly usage.
            QUOTA_FIELD: brain["quota_stop_percent"]}


# How each teacher transport is named in a condition's model entry (model-comparison tables strip teacher_* fields).
TEACHER_PROVIDERS = {"openai_responses": "OpenAI Responses API", "codex_app_server": "Codex app-server",
                     "anthropic_messages": "Anthropic Messages API", "claude_code": "Claude Code",
                     "openai_chat": "OpenAI-compatible Chat Completions",
                     "dsh": "DeepSeek Harness (Codex login)"}


def review_model_entry(ctx: EmitContext, model: Mapping[str, Any], role: str = "oeh_review") -> dict[str, Any]:
    """An oeh_review condition's model entry: OpenWAM plus the teacher model. No Codex quota field: the teacher
    runs under its own transport's limits (review.teacher), not the Codex login the quota gate probes. OEH hybrid v4's
    entry is the same teacher as its slow brain, consulted only when OpenWAM stalls (`teacher_schedule` on_stall)."""
    teacher = ctx.spec["review"]["teacher"]
    if role == "oeh_hybrid_v4":
        return {**review_model_entry(ctx, model), "teacher_schedule": "on_stall",
                "model_id": f"{model['model_id']} with {teacher['model']} as slow brain through OEH (hybrid v4)"}
    provider = TEACHER_PROVIDERS[teacher.get("api", "openai_responses")]
    return {**model, "model_id": f"{model['model_id']} reviewed by {teacher['model']} through OEH",
            "teacher_model_id": teacher["model"],
            "teacher_provider": f"{provider} (reasoning {teacher['reasoning_effort']})",
            "teacher_inputs": ["cam_head", "cam_left_wrist", "cam_right_wrist", "ee_state", "gripper_command_ledger",
                               "episode_start_ee_state", "task_instruction", "task_context", "native_step",
                               "openwam_candidate", "previous_decision_record"],
            "usage_source": f"{provider} usage per call (events.jsonl usage rows)"}


PLUGIN_HOST_PACKAGE = "oeh-plugins"  # python/oeh-plugins: oeh_policy imports oeh_plugins, which no pod venv installs


def campaign_launch_environment(ctx: EmitContext, adapter_sets: Mapping[str, str] | None = None) -> dict[str, str]:
    """Every benchmark's launch variables: the spec's, plus the pod's Codex login directory (OEH_CODEX_HOME), which the
    quota gate and the hybrid runtime read, plus the plugin host first on PYTHONPATH. A variable the adapter sets itself
    may not be given another value.

    Every benchmark's policy launch puts the plugin host (<oeh root>/python/oeh-plugins) on PYTHONPATH, whatever its
    conditions: oeh_policy imports oeh_plugins on every validate_config and, since the decision.transport registry (E1,
    #121), on every validate_review, which each benchmark's policy contract calls; the pod venvs install oeh-policy
    without its dependencies, and registry.applied exports the lock's PYTHONPATH in place of the operator's (decoupling
    charter §9.9, plugin protocol R7.5, #60 review: a lock without it fails with ModuleNotFoundError). Added once: a spec
    PYTHONPATH that already names the package is kept as written."""
    values = dict(ctx.block.get("launch_environment") or {})
    home = ctx.state.identity.get("codex_home")
    if not isinstance(home, str) or not Path(home).is_dir():
        raise CompileError("oeh-identity.json names no existing codex_home (condition 3's Codex login directory)")
    if values.setdefault(CODEX_HOME_ENV, home) != home:
        raise CompileError(f"launch_environment {CODEX_HOME_ENV} {values[CODEX_HOME_ENV]!r} is not the pod's "
                           f"recorded codex_home {home!r}")
    for variable, value in (adapter_sets or {}).items():
        if values.get(variable, value) != value:
            raise CompileError(f"launch_environment {variable} {values[variable]!r} contradicts the adapter, which "
                               f"launches every condition with {value!r}")
    package = str(ctx.state.root("oeh") / "python" / PLUGIN_HOST_PACKAGE)
    parts = [part for part in values.get("PYTHONPATH", "").split(os.pathsep) if part]
    if package not in parts:
        values["PYTHONPATH"] = os.pathsep.join([package, *parts])
    return values


# ---------------------------------------------------------------- OEH policy freezing

def freeze_subprocess(command: list[str]) -> dict[str, Any]:
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    if process.returncode != 0:
        raise CompileError(f"{' '.join(command[:3])} failed: {process.stderr.strip()[-2000:]}")
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError:
        return {}
    return result if isinstance(result, dict) else {}


# Policy config schema -> freezer. A benchmark adds its own when its OEH config is wired (a bench row's Provider: its
# `freeze`, through freezer_for). Empty since B8: its last entry, "openwam" (RoboDojo's OEH configs, oeh-policy's own
# schema), is the robodojo row's `freeze` now.
FREEZERS: dict[str, Callable[[Path, Path, Path], dict[str, Any]]] = {}


def compile_surface(adapter: str) -> dict[str, Callable[..., Any]] | None:
    """What the adapter's bench row provides the compiler (oeh_eval.plugins.COMPILE_SURFACE: emit, freeze, spec_check,
    block_keys), or None: no row for that name, or a Provider that leaves the benchmark to this module's tables. A row
    that cannot serve it (registered but not wired, half a surface) is a CompileError."""
    from . import plugins
    if plugins.manifest(adapter) is None:
        return None
    try:
        return plugins.compiler(adapter)
    except ValueError as exc:
        raise CompileError(str(exc)) from None


def _row_surface(name: str, **tables: Mapping[str, Any]) -> dict[str, Callable[..., Any]] | None:
    """compile_surface(name), refused (CompileError) when one of this module's `tables` names the benchmark too: a
    benchmark is compiled by its Provider or by the tables, never by both (one Provider, one form)."""
    surface = compile_surface(name)
    held = [table for table, entries in tables.items() if name in entries]
    if surface is not None and held:
        raise CompileError(f"benchmark {name!r} is compiled two ways: its bench row declares the compile surface and "
                           f"oeh_eval.matrix_emit {', '.join(held)} name it too; keep one")
    return surface


def freezer_for(schema: str) -> Callable[[Path, Path, Path], dict[str, Any]]:
    """The policy freezer of a schema: the freeze of the bench row named like it, else this module's table."""
    surface = _row_surface(schema, FREEZERS=FREEZERS)
    if surface is not None:
        return surface["freeze"]
    return FREEZERS[schema]


def freeze_policy(ctx: EmitContext, case_id: str, mode: str, freezer: str, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Write the filled template beside its frozen config and freeze it with the benchmark's freezer."""
    directory = ctx.case_dir(case_id)
    directory.mkdir(parents=True, exist_ok=True)
    template = directory / f"{mode}.template.json"
    frozen = directory / f"{mode}.frozen.json"
    template.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    python = Path(ctx.block["policy_env"]) / "bin/python"
    try:
        result = freezer_for(freezer)(template, frozen, python)
    except CompileError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CompileError(f"{mode} policy freeze failed: {type(exc).__name__}: {exc}") from exc
    digest = sha_file(frozen)
    return {"path": str(frozen), "sha256": digest, "template": str(template),
            "configuration_sha256": result.get("configuration_sha256", digest)}


# ---------------------------------------------------------------- the model call's bounds (shared)
# RoboDojo's section of this module until B8; these three stay here because several emitters use them (EMIT_KIT):
# CLIENT_MARGIN_SECONDS (RoboDojo, LIBERO family), check_first_decision (RoboDojo, LIBERO family, RoboTwin, VLABench,
# RoboCasa GR1), model_call_seconds (RoboDojo, LIBERO family).

# The client's timer starts before the Model's: a call bounded exactly at the client's timeout could still be cut.
CLIENT_MARGIN_SECONDS = 10.0


def check_first_decision(mode: str, cfg: Mapping[str, Any]) -> None:
    """The episode's first decision includes OpenWAM's warm-up, and the runtime gives it first_decision_seconds even
    when that is below decision_seconds, for the whole first chunk (inference and every row executed). A value below
    decision_seconds starves exactly that decision (review 2026-09-28, P0-A: the default spec's 30 s against oeh-v1's
    first fast chunks of up to 29.5 s): refuse it."""
    first = cfg.get("first_decision_seconds", cfg["decision_seconds"])
    if first < cfg["decision_seconds"]:
        raise CompileError(f"{mode}: first_decision_seconds {first:g} is below decision_seconds "
                           f"{cfg['decision_seconds']:g}; the episode's first decision (OpenWAM's warm-up and its whole "
                           f"first chunk) would get less time than any later one: set it at least equal")


def model_call_seconds(cfg: Mapping[str, Any]) -> float:
    """The longest call oeh_policy.model.Model allows (its _timeout before the first decision): a hybrid call may
    hold four decisions, and the first decision may add what first_decision_seconds allows beyond decision_seconds.
    A review call ends within review.call_seconds (plus first_call_extra_seconds on the first call)."""
    if cfg["mode"] in {"review", "review-stmem", "planner"}:
        review = cfg["review"]
        bound = review.get("call_seconds", 90) + review.get("first_call_extra_seconds", 0) + 15
        if cfg['mode'] == 'planner' and review.get('idle_wait'):
            bound = max(bound, review['idle_wait']['poll_seconds'] + 15)
        return bound
    seconds = cfg["decision_seconds"]
    warmup = max(0, cfg.get("first_decision_seconds", seconds) - seconds)
    return seconds * (4 if cfg["mode"] == "hybrid" else 1) + warmup + 15


# ---------------------------------------------------------------- pinned YAML and OpenWAM's chunk length (shared)
# Every benchmark's emitter is its bench row's (oeh_eval.robodojo_provider -> robodojo_emit, oeh_eval.robotwin_provider ->
# robotwin_emit, oeh_eval.libero_provider -> libero_emit, oeh_eval.vlabench_provider -> vlabench_emit, ...). These readers
# stay here because several emitters share them (EMIT_KIT):
# pinned_yaml (RoboTwin, VLABench, EBench, RoboCasa GR1), openwam_chunk_rows (RoboTwin, VLABench, EBench, RoboCasa GR1,
# RoboCasa365).

def pinned_yaml(ctx: EmitContext, path: Path) -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise CompileError("PyYAML is required to read the pinned RoboTwin configs: pip install "
                           "'oeh-eval[matrix]'") from exc
    return yaml.safe_load(ctx.state.read(path)) or {}


def openwam_chunk_rows(ctx: EmitContext, openwam: Path, observed: Mapping[str, Any]) -> tuple[int, str]:
    """The rows one OpenWAM generation gives the released client, derived as XPolicyLab fa431ec's server derives them.

    The server runs the deploy config without inference flags (bench_common.openwam_server.SERVER_DEFAULTS, deploy.sh's). Its sync
    executor keeps `inference_horizon` rows of each chunk, the whole chunk when null (openwam/deploy/executors/
    sync_executor.py); a chunk is num_frames - 1 actions; num_frames is configs/deploy.yaml's inference.num_frames,
    else the checkpoint config.yaml's dataloader.num_frames, 33 when its dataloader names none
    (openwam/deploy/server.py merge_deploy_cfg). Both files are read as the pod holds them (hashed into the lock), the
    checkpoint's as the observed download lists it."""
    deploy_path = openwam / "configs/deploy.yaml"
    inference = pinned_yaml(ctx, deploy_path).get("inference") or {}
    config_path = Path(observed.get("local_dir") or "").expanduser().resolve() / "config.yaml"
    training = pinned_yaml(ctx, config_path)
    if (observed.get("files_sha256") or {}).get("config.yaml") != ctx.state.file_sha(config_path):
        raise CompileError(f"{config_path} is not the config.yaml the observed checkpoint download lists")
    mode = inference.get("inference_mode")
    if str("sync" if mode is None else mode).strip().lower() != "sync":
        raise CompileError(f"{deploy_path}: inference_mode {mode!r}; review reads one sync chunk per decision")
    frames, origin = inference.get("num_frames"), "configs/deploy.yaml inference.num_frames"
    dataloader = training.get("dataloader") if isinstance(training, Mapping) else None
    if frames is None and isinstance(dataloader, Mapping):
        frames = dataloader.get("num_frames", 33)
        origin = ("checkpoint config.yaml dataloader.num_frames" if "num_frames" in dataloader else
                  "33, merge_deploy_cfg's default (the checkpoint config.yaml's dataloader names no num_frames)")
    if type(frames) is not int or frames < 2:
        raise CompileError(f"OpenWAM's chunk length is unknown: {deploy_path} sets no inference.num_frames and "
                           f"{config_path} gives {frames!r} (expected a dataloader.num_frames)")
    rows, source = frames - 1, f"{origin} {frames}, num_frames - 1 = {frames - 1} actions per chunk"
    horizon = inference.get("inference_horizon")
    if horizon is not None:
        if type(horizon) is not int or not 0 < horizon <= rows:
            raise CompileError(f"{deploy_path}: inference_horizon {horizon!r} is not a row count within the chunk")
        rows, source = horizon, f"{source}; configs/deploy.yaml inference_horizon {horizon} of them"
    return rows, (f"XPolicyLab {ctx.state.head('xpolicylab')[:7]} openwam/deploy/server.py merge_deploy_cfg and the "
                  f"sync executor, read at compile: {source}; the campaign starts the server without inference flags")


# Adapter -> emitter, for an emitter written ahead of its bench row (empty: every benchmark is compiled by its row).
EMITTERS: dict[str, Callable[[EmitContext, Mapping[str, Any]], Emitted]] = {}
# Emitters written against a loader another workstream is still replacing; run refuses them by default.
PROVISIONAL: frozenset[str] = frozenset()
# Per-case knobs: a benchmark-wide value, overridden by `case_overrides.<case_id>`.
CASE_KNOBS = ("native_step_limit", "first_decision_seconds")
# Keys each table-compiled benchmark block must declare (beyond adapter/enabled), checked before any emitter runs.
REQUIRED: dict[str, tuple[str, ...]] = {}
_COMMON_OPTIONAL = frozenset({"enabled", "launch_environment", "comparisons", "control_hz", "control_hz_source",
                              "case_overrides", "decision_seconds", *CASE_KNOBS})
OPTIONAL: dict[str, frozenset[str]] = {}


def emitter_for(adapter: str) -> Callable[[EmitContext, Mapping[str, Any]], Emitted]:
    """The adapter's bench row's emitter (the Provider's emit), else this module's."""
    surface = _row_surface(adapter, EMITTERS=EMITTERS, REQUIRED=REQUIRED, OPTIONAL=OPTIONAL)
    if surface is not None:
        return surface["emit"]
    if adapter not in EMITTERS:
        raise CompileError(f"no matrix emitter for adapter {adapter!r}")
    return EMITTERS[adapter]


def block_keys(adapter: str) -> tuple[frozenset[str], frozenset[str]]:
    """(required, optional) keys of the adapter's spec block beyond `adapter`: its bench row's block_keys over the keys
    every block may set, else this module's tables. The caller has checked emitter_for(adapter) first."""
    surface = _row_surface(adapter, REQUIRED=REQUIRED, OPTIONAL=OPTIONAL)
    if surface is None:
        return frozenset(REQUIRED[adapter]), frozenset(OPTIONAL[adapter])
    required, optional = surface["block_keys"](_COMMON_OPTIONAL)
    return frozenset(required), frozenset(optional)


def spec_check_for(adapter: str) -> Callable[[Mapping[str, Any], Mapping[str, Any], list[str], str], None] | None:
    """The bench row's check of the adapter's spec block, run when the spec loads; None for a benchmark this module
    compiles from its tables (matrix.load_spec runs those checks itself)."""
    surface = _row_surface(adapter, EMITTERS=EMITTERS)
    return None if surface is None else surface["spec_check"]
