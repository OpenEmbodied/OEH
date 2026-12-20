"""OEH Eval command-line entry points."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .bench import add_parser as add_bench_parser
from .openwam_load import add_parser as add_openwam_load_parser
from .serving import add_parser as add_serve_openwam_parser
from .campaign import run_campaign
from .codex_quota import CODEX_HOME_ENV, DEFAULT_MAX_PERCENT, CodexQuotaError, evaluate, probe
from .install import install_direct_adapter, install_oeh_adapter
from .record import validate_record
from .report import attempt_report, campaign_report
from .registry import applied, launch_environment, load_config, official_summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="oeh-eval")
    sub = parser.add_subparsers(dest="command", required=True)
    install = sub.add_parser("install-direct-adapter", help="instrument direct OpenWAM in XPolicyLab")
    install.add_argument("--xpolicylab-root", type=Path, required=True)
    install.add_argument("--shared", action="store_true",
                         help="the adapter for a shared OpenWAM service (OEHEvalOpenWAMShared)")
    install_oeh = sub.add_parser("install-oeh-adapter", help="guard the external OEH Model input boundary")
    install_oeh.add_argument("--xpolicylab-root", type=Path, required=True)
    install_oeh.add_argument("--source-policy", required=True)
    run = sub.add_parser("run", help="run one configured benchmark campaign")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--stop-after", type=int)
    report = sub.add_parser("report", help="validate and report all attempts")
    report.add_argument("--campaign", type=Path, required=True)
    report.add_argument("--config", type=Path, help="required for RoboDojo's official summarizer")
    report.add_argument("--official", action="store_true", help="run RoboDojo's native post hoc summarizer")
    verify = sub.add_parser("validate", help="verify one sealed episode")
    verify.add_argument("episode", type=Path)
    tables = sub.add_parser("tables", help="result tables and figures over per-case campaign directories")
    tables.add_argument("--campaigns", type=Path, action="append", required=True,
                        help="directory tree holding campaign output directories (repeatable)")
    tables.add_argument("--out", type=Path, required=True)
    tables.add_argument("--lock", type=Path, action="append", default=[],
                        help="matrix.lock.json: planned cases that never ran show as missing (repeatable: one lock "
                             "per compute host)")
    tables.add_argument("--panel", type=Path, help="task panel for case domains when a directory has no case.json")
    tables.add_argument("--deploy-commit", help="check every OEH source hash the campaigns froze (files under an OEH "
                                                "checkout's python/) against this commit (needs --repo)")
    tables.add_argument("--repo", type=Path, help="the OEH git repository holding --deploy-commit")
    tables.add_argument("--no-figures", action="store_true")
    tables.add_argument("--no-validate", action="store_true",
                        help="preview: read sealed records without re-hashing their evidence (never the final tables)")
    tables.add_argument("--workers", type=int, default=8, help="campaign directories loaded in parallel")
    tables.add_argument("--notes-file", type=Path,
                        help="the campaign's own notes (e.g. incidents), one per paragraph, shown first in the tables")
    tables.add_argument("--cases-from", type=Path,
                        help="restrict every table to the case ids listed in this file (one per line, # comments)")
    tables.add_argument("--variant", action="append", default=[], metavar="LABEL=DIR",
                        help="campaign directories of a further model in one model arm (OEH hybrid or review), shown "
                             "beside the main arms; refused unless each case ran the main arm's code and frozen "
                             "settings, the model aside (repeatable)")
    matrix = sub.add_parser("matrix", help="YAML campaign matrix: compile, run, status")
    steps = matrix.add_subparsers(dest="step", required=True)
    compile_ = steps.add_parser("compile", help="emit final per-case campaign configs and matrix.lock.json")
    compile_.add_argument("spec", type=Path)
    compile_.add_argument("--state", type=Path, help="pod state directory (default: the spec's state)")
    compile_.add_argument("--host-state", type=Path,
                          help="the GPU record (nvidia-smi.txt) of the pod the cases will run on (default: "
                               "<state>/hosts/<this hostname>); matrix run runs a case only on a pod whose own "
                               "record matches")
    compile_.add_argument("--out", type=Path, required=True, help="new, empty directory for configs, lock and runs")
    compile_.add_argument("--roles", help="panel case roles, comma separated (default: the spec's roles)")
    compile_.add_argument("--benchmarks", help="benchmarks, comma separated (default: the enabled ones)")
    compile_.add_argument("--cases-from", type=Path,
                          help="file listing the panel case ids to compile, one per line (# comments allowed; "
                               "default: every panel case of the selected roles)")
    compile_.add_argument("--root", action="append", default=[], metavar="NAME=PATH", help="override a spec root")
    compile_.add_argument("--openwam-reference", action="append", default=[], metavar="BENCHMARK=PATH",
                          help="optional: a sealed direct attempt (or its runtime-config-policy.json) whose "
                               "reported OpenWAM arguments become the OEH configs' frozen defaults instead of "
                               "the template's")
    run_ = steps.add_parser("run", help="verify the lock and run the selected cases, resuming sealed attempts")
    run_.add_argument("--lock", type=Path, required=True)
    run_.add_argument("--benchmark", action="append", default=[])
    run_.add_argument("--case", action="append", default=[])
    run_.add_argument("--cases-from", type=Path, help="file listing case ids, one per line (# comments allowed)")
    run_.add_argument("--shard", help="i/n: of the selected cases in lock order, run every n-th from the i-th")
    run_.add_argument("--condition", action="append", default=[], help="condition id or role (repeatable)")
    run_.add_argument("--runner-id", help="this runner's name in claims, progress and attempt records "
                                          "(default: the host name); runners sharing a volume must differ")
    run_.add_argument("--release-stale-claims", action="store_true",
                      help="set aside claims on the selected cases left by a runner the operator checked is gone")
    run_.add_argument("--gpu", type=int, help="multi-GPU pod: run this runner's attempts on this GPU index, whatever "
                                              "the lock's policy_gpu/env_gpu (RoboDojo; recorded in every attempt)")
    run_.add_argument("--rerun-interrupted", action="store_true",
                      help="move unsealed (interrupted) attempts to <case>/interrupted/ and run them again")
    run_.add_argument("--rerun-infrastructure", action="store_true",
                      help="move sealed attempts whose failure class is infrastructure (never started, killed from "
                           "outside, evidence unreadable) to <case>/superseded-infra/ and run them again")
    run_.add_argument("--allow-provisional", action="store_true",
                      help="run benchmarks whose emitter targets a loader that is still being rewritten")
    status = steps.add_parser("status", help="cases x conditions grid of sealed statuses")
    status.add_argument("--lock", type=Path, required=True)
    status.add_argument("--json", action="store_true")
    scan = sub.add_parser("scan-credentials", help="list credential-shaped strings in records (file, line, kind)")
    scan.add_argument("paths", nargs="+", type=Path)
    study = sub.add_parser("study", help="one study card (oeh.eval.study.v1): check, run, status, report, export")
    actions = study.add_subparsers(dest="action", required=True)
    for name, text in (("check", "validate the card and its plan (tasks, cases, power, budget); --pod checks this pod"),
                       ("run", "check, compile once, run this runner's cases with a live log, report when all sealed"),
                       ("status", "attempts per arm and status, runners, what remains"),
                       ("report", "tables, the card's paired analysis and the trajectory index (all attempts sealed)"),
                       ("export", "sealed attempts as oeh.trajectory.v1 archives (and optionally OpenWAM HDF5)"),
                       ("serve", "this GPU's shared OpenWAM service for the study (compiles the lock once first)"),
                       ("parity", "a continuation's attempts against the same attempts of the study it continues")):
        action = actions.add_parser(name, help=text)
        action.add_argument("--config", type=Path, required=True, help="the study card (YAML)")
        action.add_argument("--output", type=Path, help="override run.output")
        action.add_argument("--root", action="append", default=[], metavar="NAME=PATH", help="override a spec root")
        action.add_argument("--state", help="override the pod state directory (matrix.state; default: the spec's): a "
                                            "state overlay naming this checkout and its kernel")
        if name == "check":
            action.add_argument("--pod", action="store_true", help="also check this host (GPU record, roots, code)")
        if name == "run":
            action.add_argument("--runner-id", help="this runner's name (default: the host name)")
            action.add_argument("--shard", help="i/n: this runner's share of the cases, when several pods run")
            action.add_argument("--rerun-interrupted", action="store_true",
                                help="rerun attempts left unsealed by a dead pod or a double Ctrl-C")
            action.add_argument("--release-stale-claims", action="store_true",
                                help="release claims whose runner is gone (heartbeat older than 10 min)")
            action.add_argument("--heartbeat", type=float, default=300.0, help="seconds between progress lines")
            action.add_argument("--role", help="run only the cases of this panel role (e.g. pilot); a later run "
                                               "without it reuses their seals")
            action.add_argument("--rerun-infrastructure", action="store_true",
                                help="set aside and rerun attempts sealed with failure_class infrastructure (any arm)")
            action.add_argument("--arm", action="append", default=[],
                                help="run only this arm's attempts (repeatable); the study stays incomplete")
            action.add_argument("--gpu", type=int, help="multi-GPU pod: this runner's GPU index (matrix run --gpu)")
        if name == "serve":
            action.add_argument("--gpu", type=int, help="physical GPU index (default: the condition's policy_gpu)")
            action.add_argument("--warmup-obs", type=Path, help="an official obs message (JSON) run once before serving")
            action.add_argument("--instance", type=int, default=0,
                                help="remote serving (service_pool): this GPU's instance number, for several per GPU")
            action.add_argument("--print", action="store_true", help="print the service command instead of running it")
        if name in ("status", "report", "parity"):
            action.add_argument("--json", action="store_true")
        if name == "export":
            action.add_argument("--arm", action="append", default=[], help="only these arms (repeatable)")
            action.add_argument("--status", action="append", default=[],
                                help="only attempts sealed with these statuses (default: completed)")
            action.add_argument("--success-only", action="store_true", help="only natively successful attempts")
            action.add_argument("--limit", type=int, help="at most this many attempts")
            action.add_argument("--nominate", metavar="REASON",
                                help="mark the archives training-eligible with this selection reason")
            action.add_argument("--openwam", type=Path, metavar="DATASET_ROOT",
                                help="also write OpenWAM RoboDojo HDF5 episodes under this root (see the export "
                                     "section of the eval guide for what is and is not verified)")
            action.add_argument("--allow-failure", action="store_true",
                                help="with --openwam: export natively failed attempts too")
    quota = sub.add_parser("codex-quota", help="read the Codex login's rate limits through codex app-server")
    quota.add_argument("--codex-home", type=Path, default=os.environ.get(CODEX_HOME_ENV),
                       help=f"Codex login directory (default: ${CODEX_HOME_ENV})")
    quota.add_argument("--model", help="also weigh this model's own quota bucket, as the campaign does")
    quota.add_argument("--max-percent", type=float, default=DEFAULT_MAX_PERCENT)
    from .progress import add_parser as add_progress_parser
    add_progress_parser(sub)
    add_bench_parser(sub)
    add_openwam_load_parser(sub)
    add_serve_openwam_parser(sub)
    args = parser.parse_args()
    if args.command == "progress":
        from .progress import run
        raise SystemExit(run(args))
    elif args.command == "install-direct-adapter":
        print(install_direct_adapter(args.xpolicylab_root.resolve(), shared=args.shared))
    elif args.command == "install-oeh-adapter":
        print(install_oeh_adapter(args.xpolicylab_root.resolve(), args.source_policy))
    elif args.command == "run":
        try:
            config = load_config(args.config)
            environment = launch_environment(args.config)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"oeh-eval run: {args.config}: {type(exc).__name__}: {exc}")
        with applied(environment):
            result = run_campaign(config, args.output.resolve(), stop_after=args.stop_after)
        print(json.dumps({"report": str(args.output.resolve() / "report.json")
                          if (args.output.resolve() / "report.json").is_file() else None,
                          "progress": str(args.output.resolve() / "progress.json")
                          if (args.output.resolve() / "progress.json").is_file() else None,
                          "attempts": len(result["attempts"])}, indent=2))
    elif args.command == "report":
        if args.official:
            if args.config is None:
                parser.error("--config is required with --official")
            config = load_config(args.config)
            summarize = official_summary(args.config)  # the config's bench row's (RoboDojo's only)
            if summarize is None:
                raise ValueError("the selected benchmark has no post hoc summarizer for existing OEH Eval attempts; its official evaluation program runs new episodes")
            path = summarize(config, args.campaign.resolve())
            print(f"Official RoboDojo summary: {path}")
        result = campaign_report(args.campaign.resolve())
        print(json.dumps({"report": str(args.campaign.resolve() / "report.json"),
                          "attempts": len(result["attempts"]), "conditions": result["conditions"]}, indent=2))
    elif args.command == "matrix":
        raise SystemExit(_matrix(args))
    elif args.command == "scan-credentials":
        from .credentials import main as scan_main
        raise SystemExit(scan_main([str(path) for path in args.paths]))
    elif args.command == "study":
        raise SystemExit(_study(args))
    elif args.command == "bench":
        from .bench import main as bench_main
        raise SystemExit(bench_main(args))
    elif args.command == "serve-openwam":
        from .serving import main as serve_openwam_main
        raise SystemExit(serve_openwam_main(args))
    elif args.command == "openwam-load":
        from .openwam_load import main as openwam_load_main
        raise SystemExit(openwam_load_main(args))
    elif args.command == "tables":
        from .models import variant_arguments
        from .tables import build_tables, read_notes, write_tables
        if (args.deploy_commit is None) != (args.repo is None):
            parser.error("--deploy-commit and --repo go together")
        try:
            result = write_tables(build_tables(args.campaigns, lock=args.lock or None, panel=args.panel,
                                               deploy_commit=args.deploy_commit, repo=args.repo,
                                               validate=not args.no_validate, workers=args.workers,
                                               notes=read_notes(args.notes_file) if args.notes_file else (),
                                               cases_from=args.cases_from,
                                               variants=variant_arguments(args.variant) or None),
                                  args.out.resolve(), figures=not args.no_figures)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"oeh-eval tables: {type(exc).__name__}: {exc}")
        if result["figures"].get("skipped"):
            print(f"figures skipped: {result['figures']['skipped']}", file=sys.stderr)
        print(json.dumps({"tables": str(args.out.resolve() / "tables.md"), "written": result["written"]}, indent=2))
    elif args.command == "codex-quota":
        if args.codex_home is None:
            parser.error(f"--codex-home is required when {CODEX_HOME_ENV} is unset")
        try:
            found = probe(args.codex_home)
        except CodexQuotaError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            raise SystemExit(1)
        print(json.dumps({"ok": True, **found, "gate": evaluate(found, args.max_percent, args.model)}, indent=2))
    else:
        record = validate_record(args.episode.resolve())
        assessment = attempt_report(args.episode.resolve())
        print(json.dumps({"attempt_id": record["manifest"]["attempt_id"],
                          "status": assessment["status"],
                          "sealed_status": assessment["sealed_status"],
                          "status_reason": assessment["status_reason"],
                          "evidence_issues": assessment["evidence_issues"],
                          "native_valid": record["seal"]["native_outcome"]["valid"],
                          "native_success": record["seal"]["native_outcome"]["success"]}, indent=2))


def _pairs(items: list[str], flag: str) -> dict[str, str]:
    pairs = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise SystemExit(f"{flag} expects NAME=VALUE, got {item!r}")
        pairs[name] = value
    return pairs


def _matrix(args) -> int:
    from .matrix import compile_matrix, format_status, matrix_status, parse_shard, read_case_list, run_matrix
    from .matrix_emit import CompileError
    try:
        if args.step == "compile":
            lock = compile_matrix(args.spec, args.out, state=args.state, host_state=args.host_state,
                                  roles=args.roles.split(",") if args.roles else None,
                                  benchmarks=args.benchmarks.split(",") if args.benchmarks else None,
                                  roots=_pairs(args.root, "--root"),
                                  references={key: Path(value) for key, value in
                                              _pairs(args.openwam_reference, "--openwam-reference").items()},
                                  case_ids=read_case_list(args.cases_from) if args.cases_from else None)
            for warning in lock["warnings"]:
                print(f"warning: {warning}", file=sys.stderr)
            print(json.dumps({"lock": str(args.out.resolve() / "matrix.lock.json"), "cases": len(lock["cases"]),
                              "files": len(lock["files"]), "sources": len(lock["sources"]),
                              "compute": {key: lock["compute_host"][key]
                                          for key in ("hostname", "gpu_model", "driver_version")}}, indent=2))
            return 0
        if args.step == "run":
            cases = list(args.case) + (read_case_list(args.cases_from) if args.cases_from else [])
            return run_matrix(args.lock, benchmarks=args.benchmark, cases=cases,
                              shard=parse_shard(args.shard) if args.shard else None, conditions=args.condition,
                              rerun_interrupted=args.rerun_interrupted, allow_provisional=args.allow_provisional,
                              runner_id=args.runner_id, release_stale_claims=args.release_stale_claims,
                              rerun_infrastructure=args.rerun_infrastructure, gpu=args.gpu)
        status = matrix_status(args.lock)
        print(json.dumps(status, indent=2) if args.json else format_status(status))
        return 0
    except (CompileError, ValueError, OSError, KeyError, TypeError) as exc:
        detail = str(exc) if isinstance(exc, (CompileError, ValueError)) else f"{type(exc).__name__}: {exc}"
        print(f"oeh-eval matrix {args.step}: {detail}", file=sys.stderr)
        return 1


def _study(args) -> int:
    from .console import Console
    from .matrix import parse_shard
    from . import study
    roots = _pairs(args.root, "--root")
    try:
        loaded = study.load_card(args.config, output=args.output)
        if args.action == "check":
            return study.check(loaded, roots=roots, state=args.state, pod=args.pod, console=Console(stream=sys.stdout))
        if args.action == "run":
            return study.run(loaded, roots=roots, state=args.state, runner_id=args.runner_id,
                             shard=parse_shard(args.shard) if args.shard else None,
                             rerun_interrupted=args.rerun_interrupted, release_stale_claims=args.release_stale_claims,
                             heartbeat_seconds=args.heartbeat, role=args.role,
                             rerun_infrastructure=args.rerun_infrastructure, only_arms=args.arm, gpu=args.gpu)
        if args.action == "serve":
            return study.serve(loaded, roots=roots, state=args.state, gpu=args.gpu, warmup_obs=args.warmup_obs,
                               instance=args.instance, print_only=args.print,
                               console=Console(stream=sys.stderr if args.print else sys.stdout))
        if args.action == "parity":
            found = study.parity(loaded, roots=roots, state=args.state)
            print(json.dumps(found, indent=2, default=str) if args.json else study.format_parity(found))
            return 0
        if args.action == "status":
            found = study.status(loaded, roots=roots, state=args.state)
            print(json.dumps(found, indent=2, default=str) if args.json else study.format_status(found))
            return 0
        planned = study.plan(loaded, roots=roots, state=args.state)
        if planned["errors"]:
            raise study.StudyError("; ".join(planned["errors"]))
        frozen_path = Path(planned["output"]) / "study.json"
        if not frozen_path.is_file():
            raise study.StudyError(f"{frozen_path} not found: this study has not run yet")
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if args.action == "report":
            from .study_report import write_report
            written = write_report(planned, frozen, console=None if args.json else Console(stream=sys.stdout))
            print(json.dumps({key: str(value) for key, value in written.items()}, indent=2))
            return 0
        from .study_export import export_trajectories
        result = export_trajectories(planned, frozen, arms=args.arm, statuses=args.status or ["completed"],
                                     success_only=args.success_only, limit=args.limit, nominate=args.nominate,
                                     openwam_root=args.openwam, allow_failure=args.allow_failure,
                                     console=Console(stream=sys.stdout))
        print(json.dumps(result, indent=2, default=str))
        return 0 if not result["failed"] else 2
    except (study.StudyError, ValueError, OSError, KeyError, TypeError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
        print(f"oeh-eval study {args.action}: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    main()
