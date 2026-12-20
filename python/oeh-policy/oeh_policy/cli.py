"""Prepare a pinned policy configuration and install its separate XPolicyLab adapter."""
import argparse
import json
from pathlib import Path
import shutil

from .contracts import backend_checkpoint_identity, digest, encoded, file_digest, validate_config
from .takeover import SCHEDULE_FILES

ADAPTER_NAME = "OEHInternalPolicy"
OFFICIAL_DEPLOY_SHA256 = "a114b1f8168b3c170d2f20389cca63de6e9ef413b12a859e8129923c031cf685"


def install(root: Path) -> Path:
    original = root.resolve() / "policy/OpenWAM"
    if file_digest(original / "deploy.py") != OFFICIAL_DEPLOY_SHA256:
        raise ValueError("official episode loop changed; review the gateway before installing")
    target = original.parent / ADAPTER_NAME
    required = ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "deploy.yml")
    for name in required:
        if not (original / name).is_file():
            raise FileNotFoundError(original / name)
    if not (original / "OpenWAM").is_dir():
        raise FileNotFoundError(original / "OpenWAM")
    deploy = (original / "deploy.yml").read_text(encoding="utf-8")
    if "policy_name: OpenWAM" not in deploy or "eval_batch: true" not in deploy:
        raise ValueError("unexpected official deployment configuration")
    target.mkdir(exist_ok=False)
    for name in required[:3]:
        shutil.copy2(original / name, target / name)
    # The campaign's XPolicyLab request_timeout_s, the same for every RoboDojo adapter (oeh_eval.install).
    from oeh_eval.install import with_request_timeout
    (target / "deploy.yml").write_text(with_request_timeout(
        deploy.replace("policy_name: OpenWAM", f"policy_name: {ADAPTER_NAME}").replace("eval_batch: true",
                                                                                     "eval_batch: false")), encoding="utf-8")
    (target / "model.py").write_text("from oeh_policy.model import Model\n", encoding="utf-8")
    (target / "deploy.py").write_text("from oeh_policy.deploy import eval_one_episode, eval_one_episode_batch\n",
                                      encoding="utf-8")
    (target / "__init__.py").write_text("", encoding="utf-8")
    (target / "OpenWAM").symlink_to(original / "OpenWAM", target_is_directory=True)
    return target


_DIGESTS: dict[tuple[str, int, int], str] = {}


def _checkpoint_digest(path: Path) -> str:
    """file_digest, once per file version in this process: a matrix compile freezes one config per case, and the
    RoboDojo checkpoint is 25 GB."""
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _DIGESTS:
        _DIGESTS[key] = file_digest(path)
    return _DIGESTS[key]


def freeze(template: Path, output: Path) -> dict:
    cfg = json.loads(template.read_text(encoding="utf-8"))
    repo = Path(cfg["repository"]).resolve()
    cfg["repository"] = str(repo)
    cfg["kernel"] = str(Path(cfg["kernel"]).resolve())
    cfg["output"] = str(Path(cfg["output"]).resolve())
    official = cfg["openwam"]
    checkpoint = Path(official["ckpt_dir"]).resolve()
    source = Path(official["openwam_root"]).resolve()
    official["ckpt_dir"], official["openwam_root"] = str(checkpoint), str(source)
    files = {str(p.relative_to(checkpoint)): _checkpoint_digest(p) for p in sorted(checkpoint.rglob("*"))
             if p.is_file()}
    if not files:
        raise ValueError("empty checkpoint directory")
    cfg["checkpoint_sha256"] = digest(files)
    cfg["normalization_sha256"] = file_digest(checkpoint / "normalization_stats.npy")
    cfg["openwam_source_sha256"] = digest({str(p.relative_to(source)): file_digest(p)
                                          for p in sorted((source / "openwam").rglob("*.py"))})
    paths = [Path(path).resolve() for path in cfg.pop("identity_paths")]
    if cfg.get("backend"):
        # A model backend plugin (oeh_policy.model.load_backend) runs instead of OpenWAM: its checkpoint is the one
        # frozen, and its package sources join the identity files.
        backend = cfg["backend"]
        backend["ckpt_dir"] = str(Path(backend["ckpt_dir"]).resolve())
        cfg["checkpoint_sha256"], cfg["normalization_sha256"] = backend_checkpoint_identity(backend["ckpt_dir"])
        package = repo / "python" / f"oeh-backend-{backend['plugin']}"
        sources = sorted(package.rglob("*.py"))
        if not sources:
            raise ValueError(f"backend plugin {backend['plugin']!r}: no sources under {package}")
        paths.extend(path for path in sources if "tests" not in path.relative_to(package).parts)
    paths.extend([Path(cfg["kernel"]), Path(__file__).with_name("method.txt")])
    paths.extend(Path(__file__).parent.glob("*.py"))
    # The plugin host and the seams that moved out of the top-level modules (oeh_policy.backends, oeh_policy.plugins,
    # oeh_plugins): a change to them changes the identity. Only new freezes carry them; retained configurations keep
    # their bytes (decoupling charter, #60 review).
    import oeh_plugins
    for folder in (Path(__file__).parent / "backends", Path(__file__).parent / "plugins", Path(oeh_plugins.__file__).parent):
        paths.extend(sorted(folder.glob("*.py")))
    if cfg.get('mode') == 'planner':
        # Planner reuses these implementations; freeze their actual nested sources.
        paths.extend(Path(__file__).parent.rglob('*.py'))
    if cfg.get("mode") in {"review-stmem", "planner"}:
        stmem = cfg["stmem"]
        paths.append(Path(stmem["calibration_file"]).resolve())
        paths.append(Path(stmem["sam3_checkpoint"]).resolve())
        depth_root = Path(stmem["da3_checkpoint"]).resolve()
        depth_files = sorted(p for p in depth_root.rglob("*") if p.is_file())
        if not depth_files:
            raise ValueError("review-stmem requires local pinned DA3 checkpoint files before freezing")
        paths.extend(depth_files)
    if cfg.get("mode") in {"review", "review-stmem", "planner"}:
        paths.append(Path(__file__).with_name("llm_interaction_contract.md"))
        # The teacher's instructions, gate and task notes are part of the method: a lock detects any change. A
        # schedule's prompt addendum only where that schedule runs: every_chunk configs freeze the same files as before.
        # Files only: teacher/<benchmark>/ holds another benchmark's prompt set (oeh_policy.teacher.prompt_dir).
        schedule = SCHEDULE_FILES.get((cfg.get("review") or {}).get("schedule"))
        paths.extend(sorted(path for path in (Path(__file__).parent / "teacher").glob("*") if path.is_file()
                            and (path.name == schedule or path.name not in SCHEDULE_FILES.values())))
    if cfg.get("brain"):
        provider = Path(cfg["brain"]["providers"]).resolve()
        cfg["brain"]["providers"] = str(provider)
        paths.append(provider)
    cfg["identity_files"] = {str(path): file_digest(path) for path in paths}
    cfg["kernel_sha256"] = file_digest(Path(cfg["kernel"]))
    validated = validate_config(cfg)
    if cfg.get("mode") in {"review", "review-stmem", "planner"}:
        cfg = validated  # the review block's defaults are frozen explicitly: the lock records every effective value
    with output.open("xb") as stream:
        stream.write(encoded(cfg))
    return {"configuration_sha256": digest(cfg), "checkpoint_sha256": cfg["checkpoint_sha256"],
            "normalization_sha256": cfg["normalization_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("install")
    setup.add_argument("xpolicylab_root", type=Path)
    pin = commands.add_parser("freeze")
    pin.add_argument("template", type=Path)
    pin.add_argument("output", type=Path)
    check = commands.add_parser("check")
    check.add_argument("configuration", type=Path)
    evidence = commands.add_parser("check-evidence")
    evidence.add_argument("attempt", type=Path)
    evidence.add_argument("--sidecar", type=Path)
    args = parser.parse_args()
    if args.command == "install":
        print(install(args.xpolicylab_root))
    elif args.command == "freeze":
        print(json.dumps(freeze(args.template, args.output), indent=2))
    elif args.command == "check-evidence":
        from .evidence import validate_attempt
        result = validate_attempt(args.attempt, args.sidecar)
        print(json.dumps(result, indent=2))
        if not result["integrity_ok"]:
            raise SystemExit(1)
    else:
        cfg = validate_config(json.loads(args.configuration.read_text(encoding="utf-8")))
        print(json.dumps({"configuration_sha256": digest(cfg), "mode": cfg["mode"]}, indent=2))


if __name__ == "__main__":
    main()
