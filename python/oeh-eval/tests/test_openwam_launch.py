"""Every RoboDojo condition hands OpenWAM the same official source root and deploy config.

XPolicyLab's pinned launcher (setup_eval_policy_server.sh) defaults OPENWAM_ROOT to
``<launched adapter>/OpenWAM`` and passes it, plus ``<root>/configs/deploy.yaml``, to the Model. Unset,
the direct and OEH adapters report different OpenWAM arguments (runtime_config_mismatch) and an OEH
adapter without an ``OpenWAM`` link names a root that does not exist, which the OEH Model refuses.
The launcher is run here verbatim with stub Python and utility scripts.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

from oeh_eval.contracts import AttemptPlan
from oeh_eval.install import install_direct_adapter, install_oeh_adapter, oeh_adapter_issues
from oeh_eval.robodojo import RoboDojoConfig, RoboDojoScenario
from oeh_eval.runtime_config import POLICY_FILE, TRANSPORT_KEYS, openwam_differences, report_policy

FIXTURES = Path(__file__).parent / "fixtures"
LAUNCHER = FIXTURES / "xpolicylab_openwam_setup_eval_policy_server.sh"
LAUNCHER_SHA256 = "9a2d12e74bcf93eed9f6226ac1e30e96ec2ec55e972c1cff0de47bdb7a314e27"
TEMPLATE = Path(__file__).resolve().parents[2] / "oeh-policy/examples/openwam-fast.template.json"
# Keys and values of the pinned XPolicyLab policy/OpenWAM/deploy.yml (fa431ec).
DEPLOY_YML = """policy_name: OpenWAM
protocol: ws
eval_batch: true
port: null
host: localhost
bench_name: null
task_name: null
ckpt_name: null
env_cfg_type: null
action_type: ee
action_dim: null
seed: 42
gpu_id: null
openwam_root: null
ckpt_dir: null
openwam_deploy_config: null
device: cuda
replan_steps: null
default_instruction: follow the instruction
allow_dummy_policy: false
"""


def git(path):
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=OEH Eval Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], check=True)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path.resolve()
    xpl = root / "RoboDojo/XPolicyLab"
    official = xpl / "policy/OpenWAM"
    (official / "OpenWAM/configs").mkdir(parents=True)
    (official / "OpenWAM/configs/deploy.yaml").write_text("inference: {}\n")
    shutil.copy2(LAUNCHER, official / "setup_eval_policy_server.sh")
    shutil.copy2(FIXTURES / "xpolicylab_openwam_deploy.py", official / "deploy.py")
    for name in ("eval.sh", "setup_eval_env_client.sh", "model.py"):
        (official / name).write_text("# official fixture\n")
    (official / "deploy.yml").write_text(DEPLOY_YML)
    # What oeh-policy's `install` leaves: copied launcher scripts, its own deploy.yml, a link to the source.
    source = xpl / "policy/OEHInternalPolicy"
    source.mkdir()
    for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh"):
        shutil.copy2(official / name, source / name)
    (source / "deploy.yml").write_text(DEPLOY_YML.replace("policy_name: OpenWAM", "policy_name: OEHInternalPolicy")
                                       .replace("eval_batch: true", "eval_batch: false"))
    (source / "model.py").write_text("from oeh_policy.model import Model\n")
    (source / "OpenWAM").symlink_to(official / "OpenWAM", target_is_directory=True)
    (xpl / "utils").mkdir()
    (xpl / "utils/get_action_dim.sh").write_text("echo \"{'arm': [6, 6], 'ee': [1, 1]}\"\n")
    python = root / "policy-env/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGV_OUT"\n')
    python.chmod(0o755)
    checkpoint = root / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.yaml").write_text("model: fixture\n")
    adapters = {"direct": install_direct_adapter(xpl), "oeh": install_oeh_adapter(xpl, "OEHInternalPolicy")}
    return {"root": root, "xpl": xpl, "adapters": adapters, "policy_env": root / "policy-env",
            "checkpoint": checkpoint}


def launcher_model_cfg(tree, adapter, environment, name):
    """model_cfg as the pinned launcher builds it: the adapter's deploy.yml plus its --overrides."""
    out = tree["root"] / f"argv-{name}.txt"
    env = {key: value for key, value in os.environ.items() if key not in {"OPENWAM_ROOT", "OPENWAM_DEPLOY_CONFIG"}}
    env.update(environment, OPENWAM_CKPT_DIR=str(tree["checkpoint"]), ARGV_OUT=str(out))
    subprocess.run(["bash", str(adapter / "setup_eval_policy_server.sh"), "RoboDojo", "classify_objects",
                    "OpenWAM-Alpha-Sim-RoboDojo-2c13022", "arx_x5", "ee", "0", "0", str(tree["policy_env"]),
                    "4321" if name.startswith("direct") else "8765", "localhost"],
                   env=env, check=True, capture_output=True)
    argv = out.read_text().splitlines()
    cfg = yaml.safe_load(Path(argv[argv.index("--config_path") + 1]).read_text())
    for item in argv[argv.index("--overrides") + 1:]:
        key, _, value = item.partition("=")
        cfg[key] = yaml.safe_load(value)
    return cfg


def campaign(tree):
    root = tree["root"] / "RoboDojo"
    (root / "scripts").mkdir()
    (root / "scripts/robodojo.sh").write_text("# official runner fixture\n")
    (root / "src/eval_client").mkdir(parents=True)
    (root / "src/eval_client/main.py").write_text("# official eval client fixture\n")
    git(root)
    conditions = {}
    for name, kind, adapter in (("direct", "openwam_direct", "direct"), ("fast", "oeh", "oeh"),
                                ("hybrid", "oeh", "oeh")):
        conditions[name] = {
            "display_name": name,
            "policy": {"kind": kind, "dir": str(tree["adapters"][adapter]), "env": str(tree["policy_env"]),
                       "eval_env": "RoboDojo", "checkpoint_name": "ckpt", "checkpoint_dir": str(tree["checkpoint"]),
                       **({"endpoint": "uds://per-episode"} if kind == "oeh" else {})},
            "model": {"model_id": "fixture"}, "compute": {"policy_gpu": 0, "env_gpu": 0},
            "inputs": {"action_type": "ee", "action_limits": {"gripper": [0, 1]},
                       "permitted_observations": ["vision", "state", "instruction"]},
            "budgets": {"max_chunk_steps": 32, "native_step_limit": 1100, "wall_seconds": 10800},
            "evidence_requirements": ["native_result"]}
    path = tree["root"] / "campaign.json"
    path.write_text(json.dumps({"schema": "oeh.eval.campaign.v2", "benchmark": "robodojo", "split": "development",
                                "robodojo_root": str(root), "xpolicylab_root": str(tree["xpl"]),
                                "task": "classify_objects", "seeds": [0], "env_cfg": "arx_x5",
                                "conditions": conditions, "comparisons": []}))
    return RoboDojoConfig.load(path)


def test_pinned_launcher_fixture_is_unmodified():
    assert hashlib.sha256(LAUNCHER.read_bytes()).hexdigest() == LAUNCHER_SHA256


def test_every_condition_is_launched_with_one_official_openwam_root(tree):
    config = campaign(tree)
    scenario = RoboDojoScenario(config)
    root = tree["xpl"] / "policy/OpenWAM/OpenWAM"
    expected = {"OPENWAM_ROOT": str(root), "OPENWAM_DEPLOY_CONFIG": str(root / "configs/deploy.yaml")}
    for condition in config.conditions:
        plan = AttemptPlan(f"a-{condition}", "development", config.scenario(0, condition),
                           config.conditions[condition], tree["root"] / condition)
        environment = scenario.launch(plan, plan.attempt_id, plan.output / "policy-events.jsonl").environment
        assert {key: environment[key] for key in expected} == expected
    assert config.freeze_shared()["openwam_launch_env"] == expected


def test_pinned_launcher_hands_both_adapters_the_same_openwam_paths(tree):
    launch = campaign(tree).openwam_launch
    direct = launcher_model_cfg(tree, tree["adapters"]["direct"], launch, "direct")
    oeh = launcher_model_cfg(tree, tree["adapters"]["oeh"], launch, "oeh")
    for key, variable in (("openwam_root", "OPENWAM_ROOT"), ("openwam_deploy_config", "OPENWAM_DEPLOY_CONFIG")):
        assert direct[key] == oeh[key] == launch[variable]
    # Without the campaign's values each adapter names its own directory: the mismatch this prevents.
    direct = launcher_model_cfg(tree, tree["adapters"]["direct"], {}, "direct-default")
    oeh = launcher_model_cfg(tree, tree["adapters"]["oeh"], {}, "oeh-default")
    assert direct["openwam_root"].endswith("/OEHEvalOpenWAM/OpenWAM")
    assert oeh["openwam_root"].endswith("/OEHEvalOEHInternalPolicy/OpenWAM")


def test_direct_report_and_oeh_official_arguments_agree(tree, monkeypatch):
    official_arguments = pytest.importorskip("oeh_policy.model").official_arguments
    launch = campaign(tree).openwam_launch
    direct_cfg = launcher_model_cfg(tree, tree["adapters"]["direct"], launch, "direct")
    oeh_cfg = launcher_model_cfg(tree, tree["adapters"]["oeh"], launch, "oeh")
    # The OEH condition's frozen block, filled the way ops/pod/fill_pilot.py fills it.
    frozen = json.loads(TEMPLATE.read_text())["openwam"]
    frozen.update(ckpt_dir=str(tree["checkpoint"]), openwam_root=launch["OPENWAM_ROOT"],
                  openwam_deploy_config=launch["OPENWAM_DEPLOY_CONFIG"])
    reports = {}
    for name, args in (("direct", direct_cfg), ("oeh", official_arguments(frozen, oeh_cfg))):
        monkeypatch.setenv("OEH_EVAL_EVENTS", str(tree["root"] / name / "policy-events.jsonl"))
        for key, value in launch.items():
            monkeypatch.setenv(key, value)
        report_policy(args)  # what the direct wrapper and the OEH Model each record
        reported = json.loads((tree["root"] / name / POLICY_FILE).read_text())
        assert reported["environment"]["OPENWAM_ROOT"] == launch["OPENWAM_ROOT"]
        reports[name] = {k: v for k, v in reported["constructor_args"].items() if k not in TRANSPORT_KEYS}
    assert openwam_differences(reports["direct"], reports["oeh"]) == []
    assert reports["oeh"]["openwam_root"] == launch["OPENWAM_ROOT"]


def test_oeh_adapter_needs_the_official_openwam_link_and_the_pod_fixup_restores_it(tree):
    adapter = tree["adapters"]["oeh"]
    assert oeh_adapter_issues(adapter) == []
    (adapter / "OpenWAM").unlink()  # an adapter generated before this fix
    assert "OEH evaluation adapter lacks official OpenWAM source link" in oeh_adapter_issues(adapter)
    for _ in range(2):  # the one-line fix-up for existing pods; idempotent
        subprocess.run(["ln", "-sfn", "../OpenWAM/OpenWAM", str(adapter / "OpenWAM")], check=True)
    assert oeh_adapter_issues(adapter) == []


# The idempotent fix-up for adapters generated before request_timeout_s was set (run in <xpolicylab>/policy).
POD_FIXUP = ("for d in OEHEvalOpenWAM OEHInternalPolicy OEHEvalOEHInternalPolicy; do f=$d/deploy.yml; "
             "sed -i.bak '/^request_timeout_s:/d' $f && rm $f.bak && printf 'request_timeout_s: 900.0\\n' >> $f; done")


def test_every_robodojo_adapter_sets_the_same_request_timeout(tmp_path):
    install_policy = pytest.importorskip("oeh_policy.cli").install
    from oeh_eval.install import REQUEST_TIMEOUT_S, direct_adapter_issues, request_timeout_issues

    xpl = tmp_path.resolve() / "XPolicyLab"
    official = xpl / "policy/OpenWAM"
    (official / "OpenWAM/configs").mkdir(parents=True)
    shutil.copy2(FIXTURES / "xpolicylab_openwam_deploy.py", official / "deploy.py")
    for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "model.py"):
        (official / name).write_text("# official fixture\n")
    (official / "deploy.yml").write_text(DEPLOY_YML)
    direct = install_direct_adapter(xpl)
    internal = install_policy(xpl)  # oeh-policy's OEHInternalPolicy, which install_oeh_adapter copies
    oeh = install_oeh_adapter(xpl, internal.name)
    for adapter in (direct, internal, oeh):
        deploy = yaml.safe_load((adapter / "deploy.yml").read_text())
        assert deploy["request_timeout_s"] == REQUEST_TIMEOUT_S == 900.0 and deploy["policy_name"] == adapter.name
        assert request_timeout_issues(adapter) == []
        # Everything else is the official deploy.yml (policy name and eval_batch aside).
        official_keys = yaml.safe_load(DEPLOY_YML)
        assert {k: v for k, v in deploy.items() if k not in {"policy_name", "eval_batch", "request_timeout_s"}} == \
            {k: v for k, v in official_keys.items() if k not in {"policy_name", "eval_batch"}}
    assert direct_adapter_issues(direct) == [] and oeh_adapter_issues(oeh) == []
    # Adapters generated before the change: preflight refuses them until the pod fix-up has run (twice is fine).
    for adapter in (direct, internal, oeh):
        path = adapter / "deploy.yml"
        path.write_text("".join(line for line in path.read_text().splitlines(keepends=True)
                                if not line.startswith("request_timeout_s:")))
    assert "OEHEvalOpenWAM/deploy.yml must set request_timeout_s: 900.0" in direct_adapter_issues(direct)
    assert "OEHEvalOEHInternalPolicy/deploy.yml must set request_timeout_s: 900.0" in oeh_adapter_issues(oeh)
    for _ in range(2):
        subprocess.run(["bash", "-c", POD_FIXUP], cwd=xpl / "policy", check=True)
    assert all(request_timeout_issues(adapter) == [] for adapter in (direct, internal, oeh))
    assert direct_adapter_issues(direct) == [] and oeh_adapter_issues(oeh) == []


def test_the_request_timeout_covers_the_longest_hybrid_policy_call():
    from oeh_eval.install import REQUEST_TIMEOUT_S
    Model = pytest.importorskip("oeh_policy.model").Model
    model = Model.__new__(Model)
    model.cfg = json.loads(TEMPLATE.with_name("openwam-hybrid.template.json").read_text())
    model.runtime = None  # before the first decision: the longest bound
    assert model._timeout() < REQUEST_TIMEOUT_S  # 4 x 180 s + 120 s warm-up + 15 s < 900 s
