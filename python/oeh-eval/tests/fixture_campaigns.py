"""Synthetic per-case campaigns sealed through the real campaign loop and EpisodeRecorder.

Only the benchmark process is faked: ``_run_command`` writes the native result, the
policy event sidecar and (optionally) the effective runtime-config reports that an
official entry point would write. Preflight, launch bookkeeping, judgment, evidence
import, sealing and reporting are the production code paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch

from oeh_eval.campaign import run_campaign
from oeh_eval.config_common import parse_comparisons, parse_conditions
from oeh_eval.contracts import ActionContract, LaunchSpec, NativeOutcome, ScenarioSpec
from oeh_eval.record import encoded, sha_bytes, sha_file

GPT = "gpt-6-sol"
DIRECT_EVIDENCE = ["native_result", "initial_observation", "proposed_actions", "runner_log"]
OEH_EVIDENCE = DIRECT_EVIDENCE + ["executed_actions", "oeh_admission", "oeh_receipt"]
ROLE_IDS = {"direct": "openwam_direct", "oeh_fast": "openwam_oeh_fast", "oeh_hybrid": "openwam_oeh_hybrid_codex"}


def conditions(root: Path) -> dict[str, Any]:
    result = {}
    for role, condition in ROLE_IDS.items():
        oeh = role != "direct"
        model = {"model_id": "OpenWAM fixture", "checkpoint_sha256": "c" * 64}
        if role == "oeh_hybrid":
            model.update(gpt_model_id=GPT, gpt_provider="codex fixture", gpt_inputs=["camera"],
                         usage_source="fixture usage events")
        result[condition] = {
            "display_name": {"direct": "OpenWAM direct", "oeh_fast": "OpenWAM through OEH (fast)",
                             "oeh_hybrid": "OpenWAM through OEH hybrid (Codex)"}[role],
            "policy": {"kind": "oeh" if oeh else "openwam_direct", "dir": str(root / "policy" / role),
                       "env": "fixture-env", "checkpoint_name": "ckpt", "eval_env": "fixture",
                       "endpoint": "uds://fixture" if oeh else None},
            "model": model,
            "inputs": {"permitted_observations": ["vision", "state"], "action_limits": {"parity_atol": 1e-5}},
            "budgets": {"max_chunk_steps": 1, "wall_seconds": 60},
            "compute": {"concurrency": 1},
            "configuration": {"mode": role} if oeh else {},
            "evidence_requirements": OEH_EVIDENCE if oeh else DIRECT_EVIDENCE}
    return result


COMPARISONS = [
    {"id": "direct_vs_oeh_fast", "left": ROLE_IDS["direct"], "right": ROLE_IDS["oeh_fast"],
     "match_on": ["seed", "initial_observation_sha256"], "require_equal": ["budgets", "compute"]},
    {"id": "oeh_fast_vs_hybrid", "left": ROLE_IDS["oeh_fast"], "right": ROLE_IDS["oeh_hybrid"],
     "match_on": ["seed", "initial_observation_sha256"], "require_equal": ["budgets", "compute"]},
]
STATE_MATCH = ["seed", "initial_state_sha256"]  # RoboDojo's pairs: the initial observation without camera images


@dataclass(frozen=True)
class FakeConfig:
    """A CampaignAdapterConfig whose scenario fakes only the benchmark process."""
    source_file: Path
    benchmark: str
    task: str
    seeds: tuple[int, ...]
    split: str
    conditions: Mapping[str, Any]
    comparisons: tuple
    outcomes: Mapping[str, Mapping[str, Any]]
    panel_case: str | None = None
    runtime_reports: bool = False
    benchmark_settings: Mapping[str, Any] = field(default_factory=dict)
    frozen_files: Mapping[str, str] = field(default_factory=dict)  # shared files_sha256, as an adapter records it
    condition_files: Mapping[str, Mapping[str, str]] = field(default_factory=dict)  # per condition id

    def scenario(self, seed: int, condition_id: str) -> ScenarioSpec:
        condition = self.conditions[condition_id]
        return ScenarioSpec(
            benchmark=self.benchmark, task=self.task, seed=seed,
            reset={"method": "fixture reset", **({"panel_case": self.panel_case} if self.panel_case else {})},
            permitted_observations=tuple(condition.inputs["permitted_observations"]),
            action=ActionContract("fixture native action", ("action",), "fixture frame", "fixture units",
                                  condition.inputs["action_limits"], 1),
            budgets=condition.budgets, terminal_conditions=("native terminal",), assets={})

    def make_scenario(self):
        return FakeScenario(self)

    def make_judge(self):
        return FakeJudge()

    def freeze_shared(self) -> dict[str, Any]:
        return {"config_sha256": sha_file(self.source_file),
                **({"files_sha256": dict(self.frozen_files)} if self.frozen_files else {})}

    def freeze_condition(self, condition) -> dict[str, Any]:
        files = self.condition_files.get(condition.id)
        return {"compute": dict(condition.compute), **({"files_sha256": dict(files)} if files else {})}


class FakeScenario:
    def __init__(self, config: FakeConfig):
        self.config = config
        if config.runtime_reports:
            self.expected_runtime = lambda plan: {"task_name": config.task, "seed": plan.scenario.seed}

    def preflight(self, plan) -> list[str]:
        spec = self.config.outcomes[plan.condition.id]
        return [f"fixture preflight refusal for {plan.condition.id}"] if spec["status"] == "preflight_failed" else []

    def launch(self, plan, run_id, sidecar) -> LaunchSpec:
        spec = dict(self.config.outcomes[plan.condition.id], task=self.config.task, seed=plan.scenario.seed,
                    oeh=plan.condition.policy.kind == "oeh", runtime_reports=self.config.runtime_reports)
        return LaunchSpec(("fixture-benchmark", json.dumps(spec)), plan.output,
                          {"OEH_EVAL_EVENTS": str(sidecar), "OEH_EVAL_CONDITION": plan.condition.id},
                          int(plan.condition.budgets["wall_seconds"]))

    def result_path(self, plan, run_id):
        path = plan.output / "native.json"
        return path if path.is_file() else None


class FakeJudge:
    def read_native(self, plan, result_path):
        if result_path is None:
            return NativeOutcome(False, False, None, None, None, None, "native result missing")
        data = json.loads(result_path.read_text())
        return NativeOutcome(True, True, data["success"], data["score"], data["layout"], result_path)


def _rows(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """``frame`` changes only the camera image; proposals from ``diverge_at`` on are offset by 0.5."""
    descriptor = {"vision": {"frame": spec.get("frame", "fixture")}, "state": {"q": [0.0]}}
    rows = []
    if not spec.get("drop_observation"):
        rows.append({"kind": "observation", "payload": {"index": 0, "descriptor": descriptor,
                                                         "fields": sorted(descriptor), "files": [],
                                                         "sha256": sha_bytes(encoded(descriptor))}})
    for index in range(spec.get("steps", 3)):
        action = {"action": [0.1 * index + (0.5 if index >= spec.get("diverge_at", math.inf) else 0.0)] * 7}
        digest = sha_bytes(encoded(action))
        rows.append({"kind": "action_proposed", "payload": {"index": index, "action": action, "sha256": digest}})
        if spec["oeh"]:
            trace = f"t{index}"
            rows += [{"kind": "oeh_admission", "payload": {"trace_id": trace, "action_index": index,
                                                           "verdict": "allow", "proposed_action_sha256": digest}},
                     {"kind": "oeh_receipt", "payload": {"trace_id": trace, "executed_action_sha256": digest}},
                     {"kind": "action_executed", "payload": {"trace_id": trace, "action": action, "sha256": digest}}]
        else:
            rows.append({"kind": "native_step_completed", "payload": {"action_index": index, "duration_ns": 1}})
    for reason, count in (spec.get("escalations") or {}).items():
        rows += [{"kind": "escalation", "payload": {"reason": reason, "native_step": 5, "sim_time_s": 0.2}}] * count
    for reason, count in (spec.get("denied") or {}).items():
        rows += [{"kind": "escalation_denied", "payload": {"reason": reason, "cause": "model_call_budget"}}] * count
    # As the live OEH runtime writes them: a call's time is its `model_timing` row, never on the `model_call`.
    for call in range(spec.get("vla_calls", 0)):
        if spec["oeh"]:
            rows += [{"kind": "model_call", "payload": {"model_id": "OpenWAM fixture", "request_id": f"vla:e{call}",
                                                        "method": "vla_inference"}},
                     {"kind": "model_timing", "payload": {"request_id": f"vla:e{call}", "duration_ms": 50.0}}]
        else:  # the direct bridge times each call on its own row
            rows.append({"kind": "model_call", "payload": {"method": "get_action", "duration_ms": 50.0}})
    for call in range(spec.get("codex_calls", 0)):
        rows.append({"kind": "model_call", "payload": {"model_id": GPT, "request_id": f"req-{call}",
                                                       "input_sha256": "a" * 64}})
        if call < spec.get("codex_timing", spec.get("codex_calls", 0)):
            rows.append({"kind": "model_timing", "payload": {"request_id": f"req-{call}",
                                                             "duration_ms": 900.0 + 100 * call}})
        if call < spec.get("codex_usage", spec.get("codex_calls", 0)):
            rows.append({"kind": "usage", "payload": {"model_id": GPT, "request_id": f"req-{call}",
                                                      "total_tokens": 1000}})
    return rows


def fake_benchmark(command, *, cwd, env, timeout, log_path):
    """What an official entry point leaves behind for one attempt."""
    spec = json.loads(command[1])
    log_path.write_text(f"fixture benchmark process for {env['OEH_EVAL_CONDITION']}\n")
    output = Path(cwd)
    if spec["status"] in {"completed", "invalid_evidence"} or (spec["status"] == "aborted" and spec.get("native")):
        (output / "native.json").write_text(json.dumps({"success": spec["success"], "score": spec.get("score", 1.0 if spec["success"] else 0.0),
                                                        "layout": "0"}))
    Path(env["OEH_EVAL_EVENTS"]).write_bytes(b"".join(encoded(row) for row in _rows(spec)))
    if spec["runtime_reports"]:
        (output / "runtime-config-env.json").write_text(json.dumps({
            "schema": "oeh.eval.runtime_config.v1", "entry": "eval_client",
            "argv": ["main.py", "--task_name", spec["task"], "--seed", str(spec["seed"])],
            "effective": {"step_lim": 100}}))
        (output / "runtime-config-policy.json").write_text(json.dumps({
            "schema": "oeh.eval.runtime_config.v1", "entry": "openwam_model",
            "constructor_args": {"task_name": spec["task"], "seed": spec["seed"],
                                 "replan_steps": spec.get("replan_steps"), "port": 1234}}))
    return (1, None, spec.get("wall", 10.0)) if spec["status"] == "aborted" else (0, None, spec.get("wall", 10.0))


def fake_config(root: Path, benchmark: str, task: str, outcomes: Mapping[str, Mapping[str, Any]], *,
                panel_case: str | None = None, runtime_reports: bool = False, split: str = "development",
                seed: int = 0, display_names: Mapping[str, str] | None = None,
                match_on: list[str] | None = None, frozen_files: Mapping[str, str] | None = None,
                condition_files: Mapping[str, Mapping[str, str]] | None = None) -> FakeConfig:
    """``condition_files`` is keyed by role."""
    source = root / "configs" / f"{benchmark}-{task}.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"fixture": benchmark, "task": task, "outcomes": outcomes}, sort_keys=True))
    raw = conditions(root)
    for role, name in (display_names or {}).items():
        raw[ROLE_IDS[role]]["display_name"] = name
    specs = parse_conditions(raw)
    comparisons = [dict(item, match_on=match_on) if match_on else item for item in COMPARISONS]
    return FakeConfig(source, benchmark, task, (seed,), split, specs, parse_comparisons(comparisons, specs),
                      {ROLE_IDS[role]: spec for role, spec in outcomes.items()}, panel_case, runtime_reports,
                      frozen_files=frozen_files or {},
                      condition_files={ROLE_IDS[role]: files for role, files in (condition_files or {}).items()})


def build_case(root: Path, benchmark: str, task: str, outcomes: Mapping[str, Mapping[str, Any]], *,
               panel_case: str | None = None, case_json: Mapping[str, Any] | None = None,
               runtime_reports: bool = False, stop_after: int | None = None, split: str = "development",
               seed: int = 0, display_names: Mapping[str, str] | None = None, match_on: list[str] | None = None,
               frozen_files: Mapping[str, str] | None = None,
               condition_files: Mapping[str, Mapping[str, str]] | None = None) -> Path:
    """Seal one case's campaign; ``outcomes`` and ``condition_files`` are keyed by role (direct, oeh_fast,
    oeh_hybrid)."""
    output = root / benchmark / (panel_case or task)
    config = fake_config(root, benchmark, task, outcomes, panel_case=panel_case, runtime_reports=runtime_reports,
                         split=split, seed=seed, display_names=display_names, match_on=match_on,
                         frozen_files=frozen_files, condition_files=condition_files)
    if case_json is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "case.json").write_text(json.dumps({"schema": "oeh.eval.matrix_case.v1", "benchmark": benchmark,
                                                      **case_json}))
    with patch("oeh_eval.campaign._run_command", side_effect=fake_benchmark):
        run_campaign(config, output, stop_after=stop_after)
    return output


def ok(success: bool, **extra) -> dict[str, Any]:
    return {"status": "completed", "success": success, **extra}


def status(name: str, **extra) -> dict[str, Any]:
    return {"status": name, "success": True, **extra}
