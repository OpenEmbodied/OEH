"""Create a separate, instrumented direct OpenWAM policy directory for XPolicyLab."""

from __future__ import annotations

from pathlib import Path
import re
import shutil

NAME = "OEHEvalOpenWAM"
PINNED_OPENWAM_DEPLOY_SHA256 = "a114b1f8168b3c170d2f20389cca63de6e9ef413b12a859e8129923c031cf685"
MODEL_SOURCE = (
    "from oeh_eval.runtime_config import report_policy\n"
    "from XPolicyLab.policy.OpenWAM.model import Model as OfficialModel\n\n\n"
    "class Model(OfficialModel):\n"
    "    def __init__(self, model_cfg):\n"
    "        report_policy(model_cfg)\n"
    "        super().__init__(model_cfg)\n"
)
# The direct condition on a shared OpenWAM service (oeh_eval.serving): the same official adapter, whose engine is the
# session the attempt's launcher leased (oeh_policy.openwam_protocol.remote_xpolicylab_model). A separate directory,
# so the exclusive adapter stays byte for byte the one earlier campaigns locked.
SHARED_NAME = "OEHEvalOpenWAMShared"
SHARED_MODEL_SOURCE = (
    "import os\n\n"
    "from oeh_eval.runtime_config import report_policy\n"
    "from oeh_policy.openwam_protocol import SESSION_ENV, remote_xpolicylab_model\n"
    "from XPolicyLab.policy.OpenWAM.model import Model as OfficialModel\n\n\n"
    "class Model(remote_xpolicylab_model(OfficialModel)):\n"
    "    def __init__(self, model_cfg):\n"
    "        report_policy(model_cfg)\n"
    "        super().__init__(model_cfg, os.environ[SESSION_ENV])\n"
)
DEPLOY_SOURCE = (
    "from oeh_eval.direct_bridge import evaluate_direct\n\n"
    "def eval_one_episode(TASK_ENV, model_client):\n"
    "    return evaluate_direct(TASK_ENV, model_client)\n"
)
# An OEH condition's native loop must hold OEH execution leases: oeh_policy.deploy runs the official loop through
# the evaluation-owned observation boundary (direct_bridge's BridgeLog and ModelClientProxy) and authorizes and
# acknowledges every native step with the OEH Model (before_action/after_action), then drains the runtime's
# evidence into the sidecar. The generic `direct_bridge.evaluate_oeh` wrapper does neither, so with it the first
# chunk ran unauthorized and the next decision failed.
OEH_DEPLOY_SOURCE = (
    "from oeh_policy.deploy import eval_one_episode as oeh_episode\n\n"
    "def eval_one_episode(TASK_ENV, model_client):\n"
    "    return oeh_episode(TASK_ENV, model_client)\n"
)
# XPolicyLab's client bounds one update_obs/get_action by the launched policy's deploy.yml `request_timeout_s`
# (README at fa431ec: default 120 s, "raise it for slow inference"). A hybrid get_action may take
# 4 x decision_seconds plus the first decision's warm-up (oeh_policy.model), so every RoboDojo adapter carries
# the same transport safety net; OEH's own decision deadlines end a call well before it.
REQUEST_TIMEOUT_S = 900.0
_REQUEST_TIMEOUT = r"(?m)^request_timeout_s:.*$"


def with_request_timeout(deploy: str) -> str:
    """deploy.yml text carrying the campaign's `request_timeout_s` (replaced if present, else appended)."""
    line = f"request_timeout_s: {REQUEST_TIMEOUT_S}"
    if re.search(_REQUEST_TIMEOUT, deploy):
        return re.sub(_REQUEST_TIMEOUT, line, deploy)
    return (deploy.rstrip("\n") + "\n# OEH campaign transport safety net, the same for every condition.\n"
            + line + "\n")


def request_timeout_issues(policy_dir: Path) -> list[str]:
    deploy = policy_dir / "deploy.yml"
    values = re.findall(r"(?m)^request_timeout_s:\s*([^\s#]+)\s*(?:#.*)?$",
                        deploy.read_text(encoding="utf-8") if deploy.is_file() else "")
    try:
        if len(values) == 1 and float(values[0]) == REQUEST_TIMEOUT_S:
            return []
    except ValueError:
        pass
    return [f"{policy_dir.name}/deploy.yml must set request_timeout_s: {REQUEST_TIMEOUT_S}"]


def oeh_source_name(policy_dir: Path) -> str | None:
    prefix = "OEHEval"
    source = policy_dir.name[len(prefix):] if policy_dir.name.startswith(prefix) else ""
    return source if source.isidentifier() else None


def oeh_adapter_issues(policy_dir: Path) -> list[str]:
    """Require the evaluation-owned observation boundary and the lease-holding native loop for OEH conditions."""
    source_name = oeh_source_name(policy_dir)
    if source_name is None:
        return ["OEH condition must use an installed OEHEval<SourcePolicy> adapter"]
    expected_model = f"from XPolicyLab.policy.{source_name}.model import Model\n"
    issues = []
    for name, expected in (("deploy.py", OEH_DEPLOY_SOURCE), ("model.py", expected_model)):
        path = policy_dir / name
        try:
            actual = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            actual = None
        if actual != expected:
            issues.append(f"OEH evaluation adapter {name} differs from generated version")
    if not (policy_dir.parent / source_name / "model.py").is_file():
        issues.append("external OEH policy Model source is missing")
    deploy = policy_dir / "deploy.yml"
    if deploy.is_file() and f"policy_name: {policy_dir.name}" not in deploy.read_text(encoding="utf-8"):
        issues.append("OEH evaluation deploy.yml policy name differs from generated adapter")
    if not _links_official_openwam(policy_dir):
        issues.append("OEH evaluation adapter lacks official OpenWAM source link")
    issues.extend(request_timeout_issues(policy_dir))
    return issues


def _links_official_openwam(policy_dir: Path) -> bool:
    """The adapter's ``OpenWAM`` entry is a link to the vendored official source, as the launcher's default root."""
    source = policy_dir / "OpenWAM"
    expected = (policy_dir.parent / "OpenWAM/OpenWAM").resolve()
    return source.is_symlink() and source.resolve().is_dir() and source.resolve() == expected


def install_oeh_adapter(xpolicylab_root: Path, source_policy: str) -> Path:
    """Wrap an external OEH Model without copying or changing its policy logic."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", source_policy):
        raise ValueError("source policy must be a Python package name")
    original = xpolicylab_root / "policy" / source_policy
    target = xpolicylab_root / "policy" / f"OEHEval{source_policy}"
    required = ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh",
                "deploy.yml", "model.py")
    for name in required:
        if not (original / name).is_file():
            raise FileNotFoundError(original / name)
    openwam = xpolicylab_root / "policy/OpenWAM/OpenWAM"
    if not openwam.is_dir():
        raise FileNotFoundError(openwam)
    deploy = (original / "deploy.yml").read_text(encoding="utf-8")
    if not re.search(rf"(?m)^policy_name:\s*{re.escape(source_policy)}\s*$", deploy):
        raise ValueError("external OEH deploy.yml policy_name differs from source directory")
    if not re.search(r"(?m)^eval_batch:\s*(?:true|false)\s*$", deploy):
        raise ValueError("external OEH deploy.yml must declare eval_batch")
    target.mkdir(exist_ok=False)
    for name in required[:3]:
        shutil.copy2(original / name, target / name)
    deploy = re.sub(rf"(?m)^policy_name:\s*{re.escape(source_policy)}\s*$",
                    f"policy_name: {target.name}", deploy)
    deploy = re.sub(r"(?m)^eval_batch:\s*(?:true|false)\s*$", "eval_batch: false", deploy)
    (target / "deploy.yml").write_text(with_request_timeout(deploy), encoding="utf-8")
    (target / "model.py").write_text(f"from XPolicyLab.policy.{source_policy}.model import Model\n", encoding="utf-8")
    (target / "deploy.py").write_text(OEH_DEPLOY_SOURCE, encoding="utf-8")
    (target / "__init__.py").write_text("", encoding="utf-8")
    # The copied launcher defaults OPENWAM_ROOT to <this dir>/OpenWAM; the campaign sets it explicitly, and
    # the link keeps the default pointing at the same official source (as the direct adapter's does).
    (target / "OpenWAM").symlink_to(openwam, target_is_directory=True)
    return target


def direct_adapter_issues(policy_dir: Path, shared: bool = False) -> list[str]:
    """Confirm that condition 1 launches the adapter whose boundary was tested (on a shared service: the shared one)."""
    issues = []
    adapter, model = (SHARED_NAME, SHARED_MODEL_SOURCE) if shared else (NAME, MODEL_SOURCE)
    if policy_dir.name != adapter:
        issues.append(f"direct condition must use installed {adapter} adapter")
    for name, expected in (("model.py", model), ("deploy.py", DEPLOY_SOURCE)):
        path = policy_dir / name
        try:
            actual = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            actual = None
        if actual != expected:
            issues.append(f"direct adapter {name} differs from generated version")
    source = policy_dir / "OpenWAM"
    expected_source = (policy_dir.parent / "OpenWAM/OpenWAM").resolve()
    if not source.is_symlink() or not source.resolve().is_dir() or source.resolve() != expected_source:
        issues.append("direct adapter lacks official OpenWAM source link")
    issues.extend(request_timeout_issues(policy_dir))
    return issues


def install_direct_adapter(xpolicylab_root: Path, shared: bool = False) -> Path:
    adapter, model = (SHARED_NAME, SHARED_MODEL_SOURCE) if shared else (NAME, MODEL_SOURCE)
    original = xpolicylab_root / "policy/OpenWAM"
    target = xpolicylab_root / "policy" / adapter
    required = ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "deploy.yml", "model.py",
                "deploy.py")
    for name in required:
        if not (original / name).is_file():
            raise FileNotFoundError(original / name)
    if not (original / "OpenWAM").is_dir():
        raise FileNotFoundError(original / "OpenWAM")
    deploy = (original / "deploy.yml").read_text(encoding="utf-8")
    if "policy_name: OpenWAM" not in deploy or "eval_batch: true" not in deploy:
        raise ValueError("official OpenWAM deploy.yml changed; inspect before installing adapter")
    target.mkdir(exist_ok=False)
    for name in required[:3]:
        shutil.copy2(original / name, target / name)
    (target / "deploy.yml").write_text(with_request_timeout(
        deploy.replace("policy_name: OpenWAM", f"policy_name: {adapter}").replace("eval_batch: true", "eval_batch: false")),
        encoding="utf-8")
    (target / "model.py").write_text(model, encoding="utf-8")
    (target / "deploy.py").write_text(DEPLOY_SOURCE, encoding="utf-8")
    (target / "__init__.py").write_text("", encoding="utf-8")
    (target / "OpenWAM").symlink_to(original / "OpenWAM", target_is_directory=True)
    return target
