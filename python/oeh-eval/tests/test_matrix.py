"""Campaign matrix: compile the example spec against a fixture pod, lock, run with resume, status."""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from oeh_eval.contracts import ActionContract, AttemptPlan, ConditionSpec, NativeOutcome, PolicyEntry, ScenarioSpec
from oeh_eval.install import install_direct_adapter, install_oeh_adapter
from oeh_eval.libero import LiberoConfig
from oeh_eval.matrix import (CLAIM, CLAIM_STALE_SECONDS, LockError, _claim_heartbeat, case_statuses, compile_matrix,
                             default_runner_id, format_status, matrix_status, run_matrix, verify_lock)
from oeh_eval import matrix, matrix_emit, robotwin as robotwin_adapter, robotwin_provider
from oeh_eval.matrix_emit import PROVISIONAL, CompileError, freeze_versions
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.record import EpisodeRecorder, encoded, sha_bytes, sha_file
from oeh_eval.robodojo import RoboDojoConfig
from oeh_eval.tables import build_tables

from libero_world import PINNED as PINNED_OPENWAM, PLUS_PANEL_FILES, ROBOSUITE_FIXTURE
import robotwin_fixture
from robodojo_client_fixture import CLIENT, EVAL_ENV

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
REPO = PACKAGE.parents[1]
EXAMPLE = PACKAGE / "examples/matrix/oeh-v1.yaml"
ROBOTWIN_FIXTURES = HERE / "fixtures/robotwin"
PANEL = PACKAGE / "examples/task-panel.json"
PINS = {"robodojo": "ee67a1468510da7624a089164402359f2afc72c8", "xpolicylab": "fa431ecd893ee706883e64fe5fe1464ec8cd928d",
        "libero": "8f1084e3132a39270c3a13ebe37270a43ece2a01", "libero_plus": "4976dc30028e805ff8094b55501d532c48fec182",
        "robotwin": "0aeea2d669c0f8516f4d5785f0aa33ba812c14b4"}
DIRECT, FAST, HYBRID = "openwam_direct", "openwam_oeh_fast", "openwam_oeh_hybrid"
# `self.step_lim = N` in RoboDojo ee67a14 task/RoboDojo/tasks/<task>.py for the panel's six tasks.
STEP_LIMITS = {"classify_objects": 1100, "arrange_largest_number": 1050, "imitate_sorting_sequence": 1600,
               "build_tower": 1050, "put_bottles_into_dustbin": 700, "classify_objects_by_language": 1100}
OBSERVATION = {"vision": {}, "state": {}}
ACTION = {"joint": [0.1, 0.2]}

FAKE_ROBODOJO = r'''#!/bin/bash
# Fixture for RoboDojo's scripts/robodojo.sh: what the official runner leaves for one attempt.
set -euo pipefail
policy=""; task=""; seed=""; env_cfg=""; ckpt=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --policy-dir) policy="$2"; shift 2 ;; --task) task="$2"; shift 2 ;; --seed) seed="$2"; shift 2 ;;
    --env-cfg) env_cfg="$2"; shift 2 ;; --ckpt) ckpt="$2"; shift 2 ;; *) shift ;;
  esac
done
[[ -n "${FAKE_COUNTER:-}" ]] && echo "$OEH_EVAL_CONDITION" >> "$FAKE_COUNTER"
if [[ -n "${FAKE_SLEEP_SECONDS:-}" ]]; then sleep "$FAKE_SLEEP_SECONDS"; fi
if [[ "${FAKE_SIGNAL_PARENT_ON:-}" == "$OEH_EVAL_CONDITION" ]]; then kill -INT "$PPID"; sleep 0.3; fi
reports="$(dirname "$OEH_EVAL_EVENTS")"
step_lim="$(sed -n 's/.*self\.step_lim *= *\([0-9][0-9]*\).*/\1/p' "task/RoboDojo/tasks/$task.py" 2>/dev/null | head -n 1 || true)"
printf '{"schema":"oeh.eval.runtime_config.v1","entry":"openwam_model","constructor_args":{"ckpt_name":"%s","env_cfg_type":"%s","seed":%s,"task_name":"%s","openwam_root":"%s","port":%s},"environment":{}}\n' \
  "$ckpt" "$env_cfg" "$seed" "$task" "${OPENWAM_ROOT:-unset}" "$RANDOM" > "$reports/runtime-config-policy.json"
printf '{"schema":"oeh.eval.runtime_config.v1","entry":"eval_client","argv":["src/eval_client/main.py","--task_name","%s","--env_cfg_type","%s","--num_envs","1","--seed","%s"],"effective":{"step_lim":%s}}\n' \
  "$task" "$env_cfg" "$seed" "${step_lim:-0}" > "$reports/runtime-config-env.json"
dest="eval_result/RoboDojo/$task/$(basename "$policy")/arx_x5/${seed}_fixed/$ROBODOJO_RUN_ID"
mkdir -p "$dest"
if [[ "$OEH_EVAL_CONDITION" == "${FAKE_FAIL_CONDITION:-none}" ]]; then
  printf '{"eval_time":1,"success_rate":0.0,"details":{"0":{"layout_id":%s,"success":false,"score":0.25}}}\n' "$seed" > "$dest/_result.json"
else
  printf '{"eval_time":1,"success_rate":1.0,"details":{"0":{"layout_id":%s,"success":true,"score":1.0}}}\n' "$seed" > "$dest/_result.json"
fi
printf '{"kind":"observation","payload":{"sha256":"OBS_HASH","descriptor":{"vision":{},"state":{}},"fields":["state","vision"],"files":[]}}\n' > "$OEH_EVAL_EVENTS"
printf '{"kind":"action_proposed","payload":{"index":0,"sha256":"ACTION_HASH","action":{"joint":[0.1,0.2]}}}\n' >> "$OEH_EVAL_EVENTS"
if [[ "$OEH_EVAL_CONDITION" != openwam_direct ]]; then
  printf '{"kind":"oeh_admission","payload":{"verdict":"allow","trace_id":"t","action_index":0,"proposed_action_sha256":"ACTION_HASH"}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"oeh_receipt","payload":{"trace_id":"t","executed_action_sha256":"ACTION_HASH"}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"action_executed","payload":{"sha256":"ACTION_HASH","action":{"joint":[0.1,0.2]},"trace_id":"t"}}\n' >> "$OEH_EVAL_EVENTS"
fi
if [[ "$OEH_EVAL_CONDITION" == openwam_oeh_hybrid ]]; then
  printf '{"kind":"escalation","payload":{"reason":"periodic_review","native_step":375,"sim_time_s":15.0,"slow_calls":1}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"model_call","payload":{"model_id":"gpt-6-sol","request_id":"r1","input_sha256":"INPUT_HASH","duration_ms":900}}\n' >> "$OEH_EVAL_EVENTS"
  printf '{"kind":"usage","payload":{"model_id":"gpt-6-sol","request_id":"r1","total_tokens":13123}}\n' >> "$OEH_EVAL_EVENTS"
fi
'''.replace("OBS_HASH", sha_bytes(encoded(OBSERVATION))).replace("ACTION_HASH", sha_bytes(encoded(ACTION))) \
   .replace("INPUT_HASH", "a" * 64)


def fit_robodojo_client(spec: str) -> str:
    """A spec's RoboDojo limits made to fit the 120 s RoboDojo's official client gives one policy call.

    oeh-v1's own limits (fast 180 s, first call 300 s, hybrid 4 x 180 s) no longer compile on eval/stable (ledger
    item CLIENT-TO); the fixtures declare limits that fit the client less its 10 s margin, with the first decision at
    least as long as the others: fast 40 + 15 = 55 s, hybrid 4 x 18 + (40 - 18) + 15 = 109 s.
    """
    spec = spec.replace("    max_chunk_steps: 32\n",
                        "    max_chunk_steps: 32\n    decision_seconds: 40\n    first_decision_seconds: 40\n", 1)
    return spec.replace("  decision_seconds: 180       # the Codex brain's", "  decision_seconds: 18        # the Codex brain's")


def git_commit(path: Path) -> str:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "add", "."], check=True)
    subprocess.run(["git", "-C", str(path), "-c", "user.name=OEH Eval Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def write(path: Path, text: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.write_bytes if isinstance(text, bytes) else path.write_text)(text)
    return path


def checkpoint(root: Path, name: str, revision: str, weights: str) -> dict:
    directory = root / name
    write(directory / "config.yaml", f"model: {name}\n")
    write(directory / "normalization_stats.npy", f"normalizer {name}".encode())
    write(directory / weights, f"weights {name}".encode())
    files = {item.name: sha_file(item) for item in sorted(directory.iterdir())}
    observed = {"repo": f"OpenWAM/{name}", "revision": revision, "local_dir": str(directory), "files_sha256": files,
                "checkpoint_sha256": hashlib.sha256(files[weights].encode()).hexdigest(),
                "normalization_sha256": files["normalization_stats.npy"]}
    write(directory.with_name(name + ".observed.json"), json.dumps(observed, indent=2, sort_keys=True))
    return observed


def reference_attempt(path: Path, xpl: Path, checkpoint_dir: Path) -> None:
    """A sealed direct attempt whose OpenWAM arguments the OEH configs copy (the pilot's condition 1)."""
    report = write(path.parent / "reference-runtime-config-policy.json", json.dumps({
        "schema": "oeh.eval.runtime_config.v1", "entry": "openwam_model", "environment": {},
        "constructor_args": {"policy_name": "OEHEvalOpenWAM", "protocol": "ws", "eval_batch": False, "port": 40123,
                             "host": "localhost", "bench_name": "RoboDojo", "task_name": "classify_objects",
                             "ckpt_name": "OpenWAM-Alpha-Sim-RoboDojo-2c13022", "env_cfg_type": "arx_x5",
                             "action_type": "ee", "action_dim": None, "seed": 0, "gpu_id": None,
                             "openwam_root": str(xpl / "policy/OEHEvalOpenWAM/OpenWAM"), "ckpt_dir": str(checkpoint_dir),
                             "openwam_deploy_config": str(xpl / "policy/OEHEvalOpenWAM/OpenWAM/configs/deploy.yaml"),
                             "device": "cuda", "replan_steps": None, "default_instruction": "follow the instruction",
                             "allow_dummy_policy": False}}))
    scenario = ScenarioSpec("robodojo", "classify_objects", 0, {"method": "RoboDojo native reset"}, ("vision",),
                            ActionContract("ee", ("left_ee_pose",), "world", "m", {"parity_atol": 1e-5}, 32),
                            {"wall_seconds": 3600}, ("native terminal",), {})
    condition = ConditionSpec(DIRECT, "OpenWAM direct", PolicyEntry("openwam_direct", xpl, "openwam", "ckpt", "RoboDojo"),
                              {"model_id": "OpenWAM"}, {"action_type": "ee"}, {"wall_seconds": 3600}, {"concurrency": 1},
                              evidence_requirements=("native_result",))
    recorder = EpisodeRecorder(AttemptPlan(path.name, "development", scenario, condition, path), {"pilot": True})
    recorder.attach("runtime_config_policy", report)
    recorder.seal(NativeOutcome(True, True, True, 1.0, "0", None), "completed")


def build_pod(tmp: Path) -> dict:
    """The pod layout env.sh describes, with fixture sources, checkpoints and state/ files."""
    oeh, campaign = tmp / "oeh", tmp / "oeh-campaign"
    robo = campaign / "RoboDojo"
    panel = json.loads(PANEL.read_text())
    write(robo / "scripts/robodojo.sh", FAKE_ROBODOJO).chmod(0o755)
    write(robo / "src/eval_client/main.py", "# fixture official eval client\n")
    write(robo / "src/eval_client/eval_env.py", EVAL_ENV)  # its WsModelClient call fixes the client timeout
    write(robo / "env_cfg/arx_x5.yml", "collect_freq: 25\n")
    for case in panel["benchmarks"]["robodojo"]["cases"]:
        task = case["runtime_task"]
        write(robo / f"task/RoboDojo/config/{task}.yml", f"task: {task}\n")
        write(robo / f"task/RoboDojo/tasks/{task}.py",
              f"class Task:\n    def __init__(self):\n        self.step_lim = {STEP_LIMITS[task]}\n")
        layout = write(robo / case["layout"]["path"], json.dumps({"fixture_layout": task}))
        case["layout"]["sha256"] = sha_file(layout)
    heads = {"robodojo": git_commit(robo)}
    xpl = robo / "XPolicyLab"
    official = xpl / "policy/OpenWAM"
    for name in ("eval.sh", "setup_eval_policy_server.sh", "setup_eval_env_client.sh", "model.py"):
        write(official / name, "# official fixture\n")
    write(official / "deploy.py", (HERE / "fixtures/xpolicylab_openwam_deploy.py").read_bytes())
    write(official / "deploy.yml", "policy_name: OpenWAM\neval_batch: true\n")
    write(official / "OpenWAM/openwam/__init__.py", "# vendored OpenWAM fixture\n")
    # The unmodified pinned OpenWAM benchmarks/ loop and configs/deploy.yaml (the LIBERO campaigns hash them).
    shutil.copytree(PINNED_OPENWAM, official / "OpenWAM", dirs_exist_ok=True)
    shutil.copytree(ROBOTWIN_FIXTURES / "OpenWAM", official / "OpenWAM", dirs_exist_ok=True)
    for name in ("__init__.py", "server.py", "obs_preprocess.py", "policy.py"):
        write(official / "OpenWAM/openwam/deploy" / name, "# fixture placeholder for the pinned module\n")
    source = xpl / "policy/OEHInternalPolicy"
    for name in ("eval.sh", "deploy.py", "model.py", "setup_eval_policy_server.sh", "setup_eval_env_client.sh"):
        write(source / name, "# fixture OEH policy\n")
    write(source / "deploy.yml", "policy_name: OEHInternalPolicy\neval_batch: false\n")
    write(xpl / "client_server/ws/protocol/client.py", CLIENT)  # PolicyEvalClientConfig.request_timeout_s
    heads["xpolicylab"] = git_commit(xpl)
    install_direct_adapter(xpl)
    install_oeh_adapter(xpl, "OEHInternalPolicy")
    observed = checkpoint(campaign / "checkpoints", "OpenWAM-Alpha-Sim-RoboDojo",
                          "2c1302294e3ba8319bbdb2c803b7a27de9292d03", "checkpoint_step_60000.safetensors")
    # envs/openwam's python: oeh-policy's freezer runs there when the compiling env lacks oeh-policy.
    write(campaign / "envs/openwam/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n').chmod(0o755)
    kernel = write(oeh / "target/debug/oeh", b"fixture kernel")
    (campaign / "codex-home").mkdir()
    for name in ("openwam-fast.template.json", "openwam-hybrid.template.json", "libero-fast.template.json",
                 "libero-hybrid.template.json", "libero-plus-fast.template.json", "libero-plus-hybrid.template.json",
                 "robotwin-fast.template.json", "robotwin-hybrid.template.json"):
        shutil.copy(REPO / "python/oeh-policy/examples" / name, write(oeh / "python/oeh-policy/examples" / name, ""))
    shutil.copy(REPO / "providers/default.yaml", write(oeh / "providers/default.yaml", ""))
    write(oeh / "python/oeh-eval/examples/task-panel.json", json.dumps(panel, indent=2))
    write(campaign / "robodojo-asset-manifest.json", json.dumps({
        "schema": "oeh.eval.robodojo_assets.v1", "repository": "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo",
        "revision": "91f76c28d93dd20c5fa46ce6a5a1d96a4f384acd", "lfs_objects": 1,
        "objects_sha256": {"Assets/fixture.usd": "b" * 64}}))
    reference_attempt(campaign / "campaign/robodojo-pilot/out/attempts/oeheval-classify_objects-0-openwam_direct",
                      xpl, campaign / "checkpoints/OpenWAM-Alpha-Sim-RoboDojo")
    state = campaign / "state"
    # What ops/pod/00_system.sh records on each pod (this test host plays the pod).
    host_record(state, socket.gethostname(), L40S)
    write(state / "pip-freeze-RoboDojo.txt", "isaacsim==5.1.0.0\nisaaclab==2.3.0\n"
                                             "nvidia-curobo @ file:///workspace/oeh-campaign/RoboDojo/third_party/curobo\n"
                                             "torch==2.7.0+cu128\n")
    write(state / "pip-freeze-openwam.txt", "openwam==0.1.0\ntorch==2.7.1\n")
    identity = {"oeh": {"root": str(oeh), "head": "c" * 40, "branch": "fixture", "tracked_diff_sha256": "d" * 64},
                "xpolicylab": {"root": str(xpl), "head": heads["xpolicylab"]},
                "robodojo": {"root": str(robo), "head": heads["robodojo"]},
                "kernel": {"path": str(kernel), "sha256": sha_file(kernel)},
                "checkpoints": {"OpenWAM-Alpha-Sim-RoboDojo": observed}, "codex_home": str(campaign / "codex-home")}
    write(state / "oeh-identity.json", json.dumps(identity, indent=2, sort_keys=True))
    spec = EXAMPLE.read_text()
    for key, head in heads.items():
        spec = spec.replace(PINS[key], head)  # the fixture repos stand in for the pinned checkouts
    spec = fit_robodojo_client(spec)
    # These tests follow the attempts in the emitted order (direct first); the seeded order has tests of its own.
    spec += "condition_order: listed\n"
    spec_path = write(tmp / "oeh-v1.yaml", spec)
    return {"oeh": oeh, "campaign": campaign, "state": state, "spec": spec_path, "heads": heads, "xpl": xpl,
            "robo": robo, "identity": identity, "observed": observed,
            "roots": {"oeh": str(oeh), "campaign": str(campaign)}}


L40S = "NVIDIA L40S, 580.159.04, 46068 MiB\n"


def host_record(state: Path, hostname: str, nvidia_smi: str, pod_id: str = "fixturepod") -> Path:
    """state/hosts/<hostname>/{nvidia-smi.txt,pod.txt} as 00_system writes them; returns the host directory."""
    directory = state / "hosts" / hostname
    write(directory / "nvidia-smi.txt", nvidia_smi)
    write(directory / "pod.txt", f"hostname={hostname}\npod_id={pod_id}\nrecorded={time.time_ns()}\n")
    return directory


def sim_env(prefix: Path) -> Path:
    """A simulator env stand-in: a real interpreter whose path holds robosuite 1.4.0's controller config."""
    site = prefix / "lib/fixture-site"
    shutil.copytree(ROBOSUITE_FIXTURE, site / "robosuite")
    (site / "robosuite/__init__.py").write_text("raise ImportError('fixture: robosuite is located, never imported')\n")
    write(site / "robosuite-1.4.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: robosuite\nVersion: 1.4.0\n")
    python = write(prefix / "bin/python", f'#!/bin/sh\nPYTHONPATH="{site}${{PYTHONPATH:+:$PYTHONPATH}}" '
                                          f'exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    return prefix


def add_libero(pod: dict) -> None:
    """LIBERO and LIBERO-Plus checkouts holding the panel's tasks, their simulator envs and checkpoint."""
    campaign = pod["campaign"]
    panel = json.loads((pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
    for name, directory, env in (("libero", "LIBERO", "libero"), ("libero_plus", "LIBERO-plus", "libero-plus")):
        root, cases = campaign / directory, panel["benchmarks"][name]["cases"]
        suites: dict[str, list[str]] = {}
        classification: dict[str, list[dict]] = {}
        for case in cases:
            names = suites.setdefault(case["suite"], [])
            names.extend(f"fixture_task_{index}" for index in range(len(names), case["task_id"] + 1))
            names[case["task_id"]] = case["task_name"]
            # As the pinned checkouts hold them: a LIBERO-Plus perturbed name has no BDDL or init file of its own.
            bddl, init = PLUS_PANEL_FILES[case["case_id"]] if name == "libero_plus" else (
                f"{case['suite']}/{case['task_name']}.bddl", f"{case['suite']}/{case['task_name']}.pruned_init")
            write(root / "libero/libero/bddl_files" / bddl, "(define)\n")
            write(root / "libero/libero/init_files" / init, "init\n")
            classification.setdefault(case["suite"], []).append(
                {"id": case["task_id"] + 1, "name": case["task_name"], "category": case.get("category") or
                 case["domain"], "difficulty_level": case.get("difficulty_level", 1)})
        write(root / "libero/libero/benchmark/libero_suite_task_map.py",
              "libero_task_map = " + json.dumps(suites, indent=1) + "\n")
        if name == "libero_plus":
            write(root / "libero/libero/benchmark/task_classification.json", json.dumps(classification))
        pod["heads"][name] = git_commit(root)
        pod["identity"][name] = {"root": str(root), "head": pod["heads"][name]}
        sim_env(campaign / "envs" / env)
        write(pod["state"] / f"pip-freeze-{env}.txt", "mujoco==3.3.2\nrobosuite==1.4.0\n")
    pod["identity"]["checkpoints"]["OpenWAM-Alpha-Sim-LIBERO"] = checkpoint(
        campaign / "checkpoints", "OpenWAM-Alpha-Sim-LIBERO", "110b07e4d5581c81520a77419cbb0e9371df231b",
        "checkpoint_step_10690.safetensors")
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    spec = pod["spec"].read_text()
    for key in ("libero", "libero_plus"):
        spec = spec.replace(PINS[key], pod["heads"][key])
    pod["spec"].write_text(spec)


def add_robotwin(pod: dict) -> None:
    """A RoboTwin checkout of the vendored pinned files (fixtures/robotwin) with every panel task, its asset-tree
    fingerprint, envs, checkpoint and state. A panel task the vendored set lacks gets a fixture task module that
    calls `_init_task_env_` as upstream's do (the workspace-bounds derivation reads that call). The checkout is
    not the upstream commit, so tests patch the pinned RoboTwin commit to its head (robotwin_pins)."""
    campaign = pod["campaign"]
    panel = json.loads((pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
    robotwin = campaign / "RoboTwin"
    shutil.copytree(ROBOTWIN_FIXTURES / "RoboTwin", robotwin)
    for case in panel["benchmarks"]["robotwin"]["cases"]:
        task = robotwin / "envs" / f"{case['task_name']}.py"
        if not task.exists():
            write(task, f"from ._base_task import Base_Task\n\n\nclass {case['task_name']}(Base_Task):\n\n"
                        "    def setup_demo(self, **kwags):\n        super()._init_task_env_(**kwags)\n")
    write(robotwin / "description/utils/generate_episode_instructions.py", robotwin_fixture.INSTRUCTIONS)
    write(robotwin / ".gitignore", "eval_result/\n")
    pod["heads"]["robotwin"] = git_commit(robotwin)
    fingerprint(campaign / "robotwin-asset-fingerprint.json", robotwin / "assets")
    write(campaign / "envs/robotwin/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n').chmod(0o755)
    pod["identity"]["robotwin"] = {"root": str(robotwin), "head": pod["heads"]["robotwin"]}
    pod["identity"]["checkpoints"]["OpenWAM-Alpha-Sim-RoboTwin-Full"] = checkpoint(
        campaign / "checkpoints", "OpenWAM-Alpha-Sim-RoboTwin-Full", "04b96af53eeeb111c64631f822efcbb82f4b186e",
        "checkpoint_step_118655.safetensors")
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    write(pod["state"] / "pip-freeze-robotwin.txt", "sapien==3.0.0b1\nmplib==0.2.1\ntorch==2.4.1\n")
    pod["spec"].write_text(pod["spec"].read_text().replace(PINS["robotwin"], pod["heads"]["robotwin"]))


def fingerprint(output: Path, root: Path) -> Path:
    """ops/fingerprint_assets.py, run as the pod runs it."""
    subprocess.run([sys.executable, str(PACKAGE / "ops/fingerprint_assets.py"), str(output), str(root)], check=True,
                   capture_output=True)
    return output


class MatrixTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_pod(self.tmp)
        self.out = self.tmp / "matrix"
        self.environ = patch.dict(os.environ, {"FAKE_COUNTER": str(self.tmp / "runner-calls.txt")})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def robotwin(self) -> None:
        """add_robotwin, with the pinned RoboTwin commit patched to the fixture checkout's head."""
        add_robotwin(self.pod)
        from oeh_policy import robotwin as policy_robotwin
        for module, name in ((robotwin_adapter, "PINNED_ROBOTWIN_COMMIT"), (policy_robotwin, "ROBOTWIN_COMMIT")):
            patcher = patch.object(module, name, self.pod["heads"]["robotwin"])
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_accepted(self, case: dict) -> None:
        """The case config loads, freezes and passes preflight for every condition, as `matrix run` launches it."""
        path = Path(case["config"])
        with applied(launch_environment(path)):
            config = load_config(path)
            self.assertEqual(config.panel.case_id, case["case_id"])
            config.freeze_shared()
            scenario = config.make_scenario()
            for condition_id, condition in config.conditions.items():
                config.freeze_condition(condition)
                plan = AttemptPlan("preflight-only", config.split, config.scenario(config.seeds[0], condition_id),
                                   condition, self.tmp / "never-run" / condition_id)
                self.assertEqual(scenario.preflight(plan), [], (case["benchmark"], case["case_id"], condition_id))

    def compile(self, **kwargs):
        kwargs.setdefault("benchmarks", ["robodojo"])  # the base fixture pod holds RoboDojo only
        return compile_matrix(self.pod["spec"], self.out, roots=self.pod["roots"], **kwargs)

    def progress(self, runner: str | None = None) -> Path:
        return self.out / "progress" / f"{runner or default_runner_id()}.json"

    def calls(self) -> list[str]:
        path = self.tmp / "runner-calls.txt"
        return path.read_text().split() if path.is_file() else []

    def test_example_spec_compiles_every_robodojo_case_into_loadable_final_configs(self):
        lock = self.compile()
        panel = json.loads((self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
        cases = [case["case_id"] for case in panel["benchmarks"]["robodojo"]["cases"]]
        self.assertEqual([case["case_id"] for case in lock["cases"]], cases)
        self.assertEqual({case["benchmark"] for case in lock["cases"]}, {"robodojo"})
        self.assertEqual(lock["benchmarks"]["robodojo"]["emitter"], "final")
        observed = self.pod["observed"]
        source = self.pod["xpl"] / "policy/OpenWAM/OpenWAM"
        checkpoint_dir = self.pod["campaign"] / "checkpoints/OpenWAM-Alpha-Sim-RoboDojo"
        from oeh_eval.codex_quota import gated
        from oeh_policy.contracts import validate_config
        for case in lock["cases"]:
            text = Path(case["config"]).read_text()
            self.assertNotIn("FILL_", text)
            config = RoboDojoConfig.load(Path(case["config"]))
            self.assertEqual(config.panel.case_id, case["case_id"])
            self.assertEqual(list(config.conditions), [DIRECT, FAST, HYBRID])
            # What the adapter launches every condition with, and what each case config adds to it.
            self.assertEqual(config.openwam_launch, {"OPENWAM_ROOT": str(source),
                                                     "OPENWAM_DEPLOY_CONFIG": str(source / "configs/deploy.yaml")})
            data = json.loads(text)
            self.assertEqual(data["launch_environment"], {"OEH_CODEX_HOME": str(self.pod["campaign"] / "codex-home"),
                                                          "PYTHONPATH": str(self.pod["oeh"] / "python/oeh-plugins")})
            limit = STEP_LIMITS[config.task]
            # The adapter's own freeze and preflight accept every condition (request_timeout_s 900 adapters,
            # OpenWAM source link, evidence, compute, budgets, frozen OEH configuration).
            config.freeze()
            scenario = config.make_scenario()
            for condition_id, condition in config.conditions.items():
                plan = AttemptPlan("preflight-only", config.split, config.scenario(config.seeds[0], condition_id),
                                   condition, self.tmp / "never-run" / condition_id)
                self.assertEqual(scenario.preflight(plan), [], (case["case_id"], condition_id))
                self.assertEqual(scenario.expected_runtime(plan)["step_lim"], limit)
                self.assertEqual(gated(condition), condition_id == HYBRID)
            for condition in data["conditions"].values():
                self.assertEqual(condition["model"]["checkpoint_sha256"], observed["checkpoint_sha256"])
                self.assertEqual(condition["model"]["normalization_sha256"], observed["normalization_sha256"])
                self.assertEqual(condition["compute"]["driver_version"], "580.159.04")
                self.assertEqual(condition["compute"]["policy_gpu_model"], "NVIDIA L40S")
                self.assertEqual(condition["compute"]["simulator_version"],
                                 "Isaac Sim 5.1 (isaacsim 5.1.0.0, isaaclab 2.3.0, nvidia-curobo @ "
                                 "file:///workspace/oeh-campaign/RoboDojo/third_party/curobo, torch 2.7.0+cu128)")
                self.assertEqual(condition["compute"]["sim_env_identity"],
                                 "pip-freeze-sha256:" + sha_file(self.pod["state"] / "pip-freeze-RoboDojo.txt"))
                self.assertEqual(condition["budgets"]["native_step_limit"], limit)
                self.assertEqual(condition["inputs"]["embodiment"], "dual_arm_ee16")
            self.assertEqual(data["task_panel"]["sha256"], lock["panel"]["sha256"])
            hybrid = data["conditions"][HYBRID]
            self.assertEqual(hybrid["model"]["gpt_model_id"], "gpt-6-sol")
            self.assertEqual(hybrid["model"]["gpt_provider"], "codex 0.155.1 (codex exec, reasoning high)")
            # The campaign's Codex quota gate reads the threshold from the hybrid condition's model block.
            self.assertEqual(hybrid["model"]["codex_weekly_quota_max_percent"], 85)
            for condition_id in (DIRECT, FAST):
                self.assertNotIn("codex_weekly_quota_max_percent", data["conditions"][condition_id]["model"])
            for role, condition_id in (("oeh_fast", FAST), ("oeh_hybrid", HYBRID)):
                block = data["conditions"][condition_id]["configuration"]
                frozen = Path(block["policy_config"])
                self.assertEqual(block["configuration_ref"], sha_file(frozen))
                self.assertEqual(case["policy_configs"][role]["sha256"], sha_file(frozen))
                self.assertEqual(data["conditions"][condition_id]["identity_files"], [str(frozen)])
                cfg = json.loads(frozen.read_text())
                validate_config(cfg)
                # No reference attempt: the template's defaults, with the case and the paths every launcher gets.
                self.assertEqual(cfg["openwam"], {
                    "ckpt_dir": str(checkpoint_dir), "openwam_root": str(source),
                    "openwam_deploy_config": str(source / "configs/deploy.yaml"), "bench_name": "RoboDojo",
                    "env_cfg_type": "arx_x5", "action_type": "ee", "action_dim": 14, "replan_steps": None,
                    "allow_dummy_policy": False, "device": "cuda", "task_name": config.task, "seed": 0})
                self.assertEqual(cfg["openwam_source"], "template defaults; the launcher's own model_cfg is "
                                                        "authoritative at run time")
                self.assertEqual(cfg["native_step_limit"], limit)
                self.assertEqual(cfg["native_step_limit_source"][-len(f"{config.task}.py: {limit}"):],
                                 f"{config.task}.py: {limit}")
                self.assertEqual((cfg["embodiment"], cfg["first_decision_seconds"]), ("dual_arm_ee16", 40))
            hybrid_cfg = json.loads(Path(hybrid["configuration"]["policy_config"]).read_text())
            self.assertEqual(hybrid_cfg["brain"], {"provider": "codex", "model": "gpt-6-sol",
                                                   "providers": str(self.pod["oeh"] / "providers/default.yaml"),
                                                   "max_calls": 40, "max_tokens": 2048})
            self.assertEqual(hybrid_cfg["decision_seconds"], 18)  # the fixture brain limit (fit_robodojo_client)
            self.assertEqual(hybrid_cfg["escalation"], {"control_hz": 25, "review_period_s": 15, "cooldown_s": 5,
                                                        "stall_window_s": 2, "stall_min_travel_m": 0.01,
                                                        "stall_gripper_reversals": 3})
        self.assertEqual(lock["spec"]["sha256"], sha_file(self.pod["spec"]))
        for path, digest in lock["files"].items():
            self.assertEqual(sha_file(Path(path)), digest)
        for name in ("oeh-identity.json", f"hosts/{socket.gethostname()}/nvidia-smi.txt", "pip-freeze-RoboDojo.txt",
                     "pip-freeze-openwam.txt"):
            self.assertIn(str(self.pod["state"] / name), lock["sources"])
        self.assertEqual(lock["warnings"], [])
        verify_lock(self.out / "matrix.lock.json")

    def test_an_openwam_reference_attempt_is_optional_and_supplies_the_defaults(self):
        attempt = self.pod["campaign"] / "campaign/robodojo-pilot/out/attempts/oeheval-classify_objects-0-openwam_direct"
        source = self.pod["xpl"] / "policy/OpenWAM/OpenWAM"
        by_flag = compile_matrix(self.pod["spec"], self.out, roots=self.pod["roots"], benchmarks=["robodojo"],
                                 references={"robodojo": attempt})
        spec = self.spec_variant("reference", lambda data: data["benchmarks"]["robodojo"].update(
            openwam_reference=str(attempt)))
        by_spec = compile_matrix(spec, self.tmp / "by-spec", roots=self.pod["roots"], benchmarks=["robodojo"])
        for lock in (by_flag, by_spec):
            self.assertIn("OpenWAM defaults copied from oeheval-classify_objects-0-openwam_direct (sealed completed)",
                          " ".join(lock["warnings"]))
            # The reference reported its adapter's own OpenWAM link; the adapter launches every condition with
            # the vendored source instead, and the frozen config names that.
            self.assertTrue(any("openwam.openwam_root: the reference attempt reported" in item
                                for item in lock["warnings"]))
            for case in lock["cases"]:
                task = json.loads(Path(case["config"]).read_text())["task"]
                cfg = json.loads(Path(case["policy_configs"]["oeh_fast"]["path"]).read_text())
                self.assertEqual((cfg["openwam"]["task_name"], cfg["openwam"]["seed"]), (task, 0))
                self.assertEqual(cfg["openwam"]["default_instruction"], "follow the instruction")
                self.assertEqual((cfg["openwam"]["openwam_root"], cfg["openwam"]["openwam_deploy_config"]),
                                 (str(source), str(source / "configs/deploy.yaml")))
                self.assertNotIn("policy_name", cfg["openwam"])
                self.assertTrue(cfg["openwam_source"].startswith("constructor_args a direct attempt reported"))

    def test_launch_variables_may_not_contradict_the_adapter_or_the_pod(self):
        robodojo = lambda data: data["benchmarks"]["robodojo"]
        for label, launch, error in (
                ("root", {"OPENWAM_ROOT": "/elsewhere/OpenWAM"}, "launch_environment OPENWAM_ROOT '/elsewhere/OpenWAM' "
                                                                 "contradicts the adapter"),
                ("home", {"OEH_CODEX_HOME": "/elsewhere/codex"}, "is not the pod's recorded codex_home")):
            spec = self.spec_variant(label, lambda data: robodojo(data).update(launch_environment=launch))
            with self.assertRaisesRegex(CompileError, error):
                compile_matrix(spec, self.tmp / label, roots=self.pod["roots"], roles=["pilot"],
                               benchmarks=["robodojo"])
        agreeing = {"OPENWAM_ROOT": str(self.pod["xpl"] / "policy/OpenWAM/OpenWAM"), "EXTRA_FLAG": "1"}
        spec = self.spec_variant("agree", lambda data: robodojo(data).update(launch_environment=agreeing))
        lock = compile_matrix(spec, self.tmp / "agree", roots=self.pod["roots"], roles=["pilot"],
                              benchmarks=["robodojo"])
        self.assertEqual(lock["benchmarks"]["robodojo"]["launch_environment"],
                         {**agreeing, "OEH_CODEX_HOME": str(self.pod["campaign"] / "codex-home"),
                          "PYTHONPATH": str(self.pod["oeh"] / "python/oeh-plugins")})
        # The frozen OEH configs must name what RoboDojoConfig.openwam_launch hands the launchers.
        wrong = {"OPENWAM_ROOT": "/elsewhere/OpenWAM", "OPENWAM_DEPLOY_CONFIG": "/elsewhere/OpenWAM/configs/deploy.yaml"}
        with patch("oeh_eval.robodojo_emit.robodojo_openwam_launch", return_value=wrong):
            with self.assertRaisesRegex(CompileError, "openwam_oeh_fast freezes openwam.openwam_root "
                                                      "'/elsewhere/OpenWAM', but every launcher is given"):
                compile_matrix(self.pod["spec"], self.tmp / "diverged", roots=self.pod["roots"], roles=["pilot"],
                               benchmarks=["robodojo"])
        identity = json.loads((self.pod["state"] / "oeh-identity.json").read_text())
        del identity["codex_home"]
        (self.pod["state"] / "oeh-identity.json").write_text(json.dumps(identity))
        with self.assertRaisesRegex(CompileError, "names no existing codex_home"):
            compile_matrix(self.pod["spec"], self.tmp / "no-home", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])

    def test_compile_freezes_through_the_policy_env_without_oeh_policy(self):
        with patch.dict(sys.modules, {"oeh_policy.cli": None}):
            lock = self.compile(roles=["pilot"])
        from oeh_policy.contracts import validate_config
        for role, item in lock["cases"][0]["policy_configs"].items():
            cfg = validate_config(json.loads(Path(item["path"]).read_text()))
            self.assertEqual(cfg["mode"], {"oeh_fast": "fast", "oeh_hybrid": "hybrid"}[role])
            self.assertEqual(item["sha256"], sha_file(Path(item["path"])))
        verify_lock(self.out / "matrix.lock.json")

    def test_launch_environment_is_frozen_in_each_config_and_applied_by_plain_run(self):
        # The spec's launch_environment names the packages a launch imports (ops env.sh's set); the lock adds the
        # plugin host in front and then starts on its own: the frozen PYTHONPATH replaces the operator's.
        packages = os.environ.get("PYTHONPATH") or os.pathsep.join(entry for entry in sys.path if entry)
        spec = self.spec_variant("plain-run", lambda data: data["benchmarks"]["robodojo"].update(launch_environment={"PYTHONPATH": packages}))
        lock = compile_matrix(spec, self.tmp / "plain-run", roots=self.pod["roots"], roles=["pilot"], benchmarks=["robodojo"])
        case = lock["cases"][0]
        launch = lock["benchmarks"]["robodojo"]["launch_environment"]
        home = self.pod["campaign"] / "codex-home"
        self.assertEqual(launch, {"OEH_CODEX_HOME": str(home),
                                  "PYTHONPATH": os.pathsep.join([str(self.pod["oeh"] / "python/oeh-plugins"), packages])})
        self.assertEqual(json.loads(Path(case["config"]).read_text())["launch_environment"], launch)
        # A stray OPENWAM_ROOT in the operator's shell loses to the adapter's launch variables. The operator's PYTHONPATH
        # stays for the `oeh_eval.cli` process itself (ops env.sh sets it before the cli imports anything); what the run
        # exports to every runner is the lock's own, in place of it (registry.applied, test_applied_* below).
        environment = {**{key: value for key, value in os.environ.items() if key not in launch or key == "PYTHONPATH"},
                       "OPENWAM_ROOT": str(self.tmp / "stray-openwam")}
        output = self.tmp / "plain-run"
        process = subprocess.run([sys.executable, "-m", "oeh_eval.cli", "run", "--config", case["config"],
                                  "--output", str(output)], capture_output=True, text=True, env=environment)
        self.assertEqual(process.returncode, 0, process.stderr)
        attempts = {condition_id: next(path for path in (output / "attempts").iterdir()
                                       if path.name.endswith(condition_id)) for condition_id in (DIRECT, FAST, HYBRID)}
        for condition_id, attempt in attempts.items():
            self.assertEqual(json.loads((attempt / "seal.json").read_text())["status"], "completed", condition_id)
            reported = json.loads((attempt / "runtime-config-policy.json").read_text())["constructor_args"]
            self.assertEqual(reported["openwam_root"], str(self.pod["xpl"] / "policy/OpenWAM/OpenWAM"))
        # The quota gate probed the Codex login the config names, before and after the hybrid episode.
        events = [json.loads(line) for line in (attempts[HYBRID] / "events.jsonl").read_text().splitlines()]
        quota = [event["payload"] for event in events if event["kind"] == "codex_quota"]
        self.assertEqual([(item["phase"], item["ok"], item["codex_home"]) for item in quota],
                         [("before", True, str(home.resolve())), ("after", True, str(home.resolve()))])
        self.assertEqual(quota[0]["gate"]["max_used_percent"], 85)
        from oeh_eval.registry import launch_environment
        broken = self.tmp / "broken-config.json"
        broken.write_text(json.dumps({**json.loads(Path(case["config"]).read_text()),
                                      "launch_environment": {"OPENWAM_ROOT": 5}}))
        with self.assertRaisesRegex(ValueError, "launch_environment must map variable names to strings"):
            launch_environment(broken)

    def test_lock_verification_catches_changed_outputs_inputs_and_lock(self):
        lock = self.compile(roles=["pilot"])
        config = Path(lock["cases"][0]["config"])
        original = config.read_text()
        config.write_text(original.replace('"wall_seconds": 10800', '"wall_seconds": 10801'))
        with self.assertRaisesRegex(LockError, "file changed: .*classify_objects"):
            verify_lock(self.out / "matrix.lock.json")
        with self.assertRaises(LockError):
            run_matrix(self.out / "matrix.lock.json")
        config.write_text(original)
        verify_lock(self.out / "matrix.lock.json")
        nvidia = self.pod["state"] / "hosts" / socket.gethostname() / "nvidia-smi.txt"
        nvidia.write_text("NVIDIA H100, 595.1, 81559 MiB\n")
        with self.assertRaisesRegex(LockError, "source changed: .*nvidia-smi.txt"):
            verify_lock(self.out / "matrix.lock.json")
        nvidia.write_text(L40S)
        path = self.out / "matrix.lock.json"
        data = json.loads(path.read_text())
        data["brain"]["max_calls"] = 80
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(LockError, "edited after compile"):
            verify_lock(path)
        self.assertEqual(self.calls(), [])

    def test_compute_identity_is_the_compiling_hosts_record_or_the_named_one(self):
        state, here = self.pod["state"], socket.gethostname()
        # A shared state/nvidia-smi.txt (from before per-host records) is never read.
        write(state / "nvidia-smi.txt", "NVIDIA H100 80GB HBM3, 595.1, 81559 MiB\n")
        lock = self.compile(roles=["pilot"])
        record = state / "hosts" / here
        self.assertEqual({key: value for key, value in lock["compute_host"].items() if key != "pod"},
                         {"host_state": str(record), "hostname": here, "nvidia_smi": str(record / "nvidia-smi.txt"),
                          "nvidia_smi_sha256": sha_file(record / "nvidia-smi.txt"), "gpu_model": "NVIDIA L40S",
                          "driver_version": "580.159.04"})
        self.assertEqual({key: lock["compute_host"]["pod"][key] for key in ("hostname", "pod_id")},
                         {"hostname": here, "pod_id": "fixturepod"})
        self.assertEqual(lock["cases"][0]["compute"], {"gpu_model": "NVIDIA L40S", "driver_version": "580.159.04"})
        self.assertIn(str(record / "nvidia-smi.txt"), lock["sources"])
        self.assertNotIn(str(record / "pod.txt"), lock["sources"])
        self.assertNotIn(str(state / "nvidia-smi.txt"), lock["sources"])
        # 00_system rewrites pod.txt on every boot; the lock still verifies.
        host_record(state, here, L40S, pod_id="rebooted")
        verify_lock(self.out / "matrix.lock.json")
        # Compiling for another pod: its record names the compute identity every case freezes.
        other = host_record(state, "pod-b", "NVIDIA L40S, 570.172.08, 46068 MiB\n", pod_id="podb")
        process = cli("matrix", "compile", str(self.pod["spec"]), "--roles", "pilot", "--benchmarks", "robodojo",
                      "--root", f"oeh={self.pod['oeh']}", "--root", f"campaign={self.pod['campaign']}",
                      "--host-state", str(other), "--out", str(self.tmp / "for-pod-b"))
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)["compute"],
                         {"hostname": "pod-b", "gpu_model": "NVIDIA L40S", "driver_version": "570.172.08"})
        config = json.loads(Path(json.loads((self.tmp / "for-pod-b/matrix.lock.json").read_text())["cases"][0]["config"])
                            .read_text())
        self.assertEqual({c["compute"]["driver_version"] for c in config["conditions"].values()}, {"570.172.08"})
        # No record for the compiling host: nothing is emitted.
        shutil.rmtree(record)
        with self.assertRaisesRegex(CompileError, f"hosts/{re.escape(here)}/nvidia-smi.txt missing: run "
                                                  "ops/pod/00_system.sh on the pod that will run these cases"):
            compile_matrix(self.pod["spec"], self.tmp / "no-record", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])
        self.assertFalse((self.tmp / "no-record").exists())
        write(record / "nvidia-smi.txt", "NVIDIA L40S, 580.159.04, 46068 MiB\nNVIDIA L40S, 570.172.08, 46068 MiB\n")
        with self.assertRaisesRegex(CompileError, "GPUs differ in model or driver"):
            compile_matrix(self.pod["spec"], self.tmp / "mixed", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])

    def test_a_case_runs_only_on_a_host_whose_gpu_record_matches_its_compute_identity(self):
        lock = self.compile(roles=["pilot"])
        lock_path, case = self.out / "matrix.lock.json", lock["cases"][0]
        state, key = self.pod["state"], f"robodojo/{lock['cases'][0]['case_id']}"
        host_record(state, "pod-b", "NVIDIA L40S, 570.172.08, 46068 MiB\n")
        with patch("socket.gethostname", return_value="pod-b"):
            self.assertEqual(run_matrix(lock_path), 2)
            reason = json.loads(self.progress("pod-b").read_text())["skipped"][key]
        self.assertEqual(reason, f"this host (pod-b) records NVIDIA L40S driver 570.172.08 "
                                 f"({state / 'hosts/pod-b/nvidia-smi.txt'}), but the case is locked to NVIDIA L40S "
                                 "driver 580.159.04; run it on a matching pod, or compile a matrix for this host "
                                 "(matrix compile --host-state)")
        with patch("socket.gethostname", return_value="pod-c"):
            self.assertEqual(run_matrix(lock_path), 2)
            reason = json.loads(self.progress("pod-c").read_text())["skipped"][key]
        self.assertIn("this host (pod-c) has no GPU record", reason)
        self.assertEqual((self.calls(), (Path(case["output"]) / CLAIM).exists()), ([], False))
        # Another pod with the same GPU model and driver runs it; the attempts record that runner.
        host_record(state, "pod-d", L40S)
        with patch("socket.gethostname", return_value="pod-d"):
            self.assertEqual(run_matrix(lock_path), 0)
        self.assertEqual(self.calls(), [DIRECT, FAST, HYBRID])
        attempt = next(Path(case["output"], "attempts").iterdir())
        execution = next(json.loads(line)["payload"] for line in (attempt / "events.jsonl").read_text().splitlines()
                         if json.loads(line)["kind"] == "execution")
        self.assertEqual(execution["runner"]["host"], "pod-d")
        # Nothing is left to run, so a mismatched host passes over the case without skipping it.
        with patch("socket.gethostname", return_value="pod-b"):
            self.assertEqual(run_matrix(lock_path), 0)
        self.assertEqual(len(self.calls()), 3)
        self.assertIn("compute: NVIDIA L40S driver 580.159.04 (recorded by", format_status(matrix_status(lock_path)))

    def test_lock_holds_the_pinned_checkouts_and_official_sources(self):
        lock = self.compile(roles=["pilot"])
        robo, xpl = self.pod["robo"], self.pod["xpl"]
        self.assertEqual(lock["benchmarks"]["robodojo"]["pins"],
                         {"robodojo": {"root": str(robo), "head": self.pod["heads"]["robodojo"], "dirty": [],
                                       "diff_sha256": hashlib.sha256(b"").hexdigest()},
                          "xpolicylab": {"root": str(xpl), "head": self.pod["heads"]["xpolicylab"], "dirty": [],
                                         "diff_sha256": hashlib.sha256(b"").hexdigest()}})
        for path in (robo / "scripts/robodojo.sh", robo / "src/eval_client/main.py", xpl / "policy/OpenWAM/deploy.py",
                     xpl / "policy/OEHEvalOpenWAM/deploy.yml", xpl / "policy/OEHEvalOEHInternalPolicy/model.py",
                     xpl / "policy/OEHInternalPolicy/model.py"):
            self.assertIn(str(path), lock["sources"])
        script = robo / "scripts/robodojo.sh"
        script.write_text(script.read_text() + "\n# a different official runner\n")
        subprocess.run(["git", "-C", str(robo), "-c", "user.name=x", "-c", "user.email=x@x.invalid", "commit",
                        "-qam", "move the pinned checkout"], check=True)
        with self.assertRaises(LockError) as caught:
            verify_lock(self.out / "matrix.lock.json")
        self.assertIn(f"robodojo: robodojo checkout {robo} is at", str(caught.exception))
        self.assertIn(f"source changed: {script}", str(caught.exception))

    def test_lock_holds_each_pinned_checkouts_tracked_edits(self):
        """PIN-DIFF: a tracked edit under an unchanged HEAD moves the pin; untracked files do not."""
        robo, xpl = self.pod["robo"], self.pod["xpl"]
        task = next((robo / "task/RoboDojo/config").glob("*.yml"))
        original = task.read_text()
        task.write_text(original + "# patched before compile\n")  # a deliberate, locked edit
        lock = self.compile(roles=["pilot"])
        pins = lock["benchmarks"]["robodojo"]["pins"]
        self.assertEqual(pins["robodojo"]["dirty"], [str(task.relative_to(robo))])
        self.assertEqual(pins["xpolicylab"]["dirty"], [])
        self.assertEqual(pins["xpolicylab"]["diff_sha256"], hashlib.sha256(b"").hexdigest())
        lock_path = self.out / "matrix.lock.json"
        verify_lock(lock_path)
        write(robo / "eval_result/new-output.txt", "untracked\n")
        write(xpl / "policy/OpenWAM/scratch.txt", "untracked\n")
        verify_lock(lock_path)
        task.write_text(original + "# another edit\n")
        with self.assertRaisesRegex(LockError, f"robodojo: robodojo checkout {re.escape(str(robo))} has tracked edits "
                                               "other than the locked ones"):
            verify_lock(lock_path)
        task.write_text(original)  # undoing the locked patch moves the pin too
        with self.assertRaisesRegex(LockError, r"now clean, locked \['task/RoboDojo/config/"):
            verify_lock(lock_path)
        task.write_text(original + "# patched before compile\n")
        verify_lock(lock_path)
        # A staged edit counts as a working-tree one; HEAD has not moved.
        deploy = xpl / "policy/OpenWAM/deploy.yml"
        deploy.write_text(deploy.read_text() + "eval_batch: false\n")
        subprocess.run(["git", "-C", str(xpl), "add", "policy/OpenWAM/deploy.yml"], check=True)
        with self.assertRaises(LockError) as caught:
            verify_lock(lock_path)
        self.assertIn(f"robodojo: xpolicylab checkout {xpl} has tracked edits", str(caught.exception))
        self.assertIn("now ['policy/OpenWAM/deploy.yml']", str(caught.exception))
        with self.assertRaises(LockError):
            run_matrix(lock_path)
        self.assertEqual(self.calls(), [])
        # A lock compiled before PIN-DIFF holds heads only and still verifies by head.
        data = json.loads(lock_path.read_text())
        for pin in data["benchmarks"]["robodojo"]["pins"].values():
            del pin["diff_sha256"], pin["dirty"]
        data["body_sha256"] = hashlib.sha256(matrix._canonical(
            {key: value for key, value in data.items() if key != "body_sha256"})).hexdigest()
        lock_path.write_text(json.dumps(data))
        verify_lock(lock_path)

    def test_each_case_runs_its_conditions_in_the_seeded_order_the_lock_records(self):
        """ORDER: a reproducible per-case permutation, recorded in the lock and case.json, followed by the run."""
        self.pod["spec"].write_text(self.pod["spec"].read_text().replace("condition_order: listed\n", ""))
        lock = self.compile()
        self.assertEqual(lock["condition_order"], "seeded")
        orders = []
        for case in lock["cases"]:
            [(seed, order)] = case["condition_order"].items()
            self.assertEqual(seed, str(case["seeds"][0]))
            self.assertEqual(sorted(order), sorted(case["condition_roles"]))
            self.assertEqual(order, matrix.condition_order("seeded", lock["matrix_id"], "robodojo", case["case_id"],
                                                           case["seeds"][0], list(case["condition_roles"])))
            orders.append(tuple(order))
        self.assertGreater(len(set(orders)), 1)  # not one fixed order for every case
        self.assertNotEqual({order[0] for order in orders}, {DIRECT})
        # Recompiling reproduces every order.
        again = compile_matrix(self.pod["spec"], self.tmp / "again", roots=self.pod["roots"], benchmarks=["robodojo"])
        self.assertEqual([case["condition_order"] for case in again["cases"]],
                         [case["condition_order"] for case in lock["cases"]])
        # The run follows the recorded order; after the first attempt, it finishes an open comparison first.
        case = next(case for case in lock["cases"] if case["case_role"] == "pilot" and
                    next(iter(case["condition_order"].values()))[0] != DIRECT)
        order = next(iter(case["condition_order"].values()))
        pairs = {(DIRECT, FAST), (FAST, DIRECT), (FAST, HYBRID), (HYBRID, FAST)}
        expected, pending = [], list(order)
        while pending:
            following = next((item for item in pending if any((item, done) in pairs for done in expected)), pending[0])
            pending.remove(following)
            expected.append(following)
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", cases=[case["case_id"]]), 0)
        self.assertEqual(self.calls(), expected)
        self.assertEqual(self.calls()[0], order[0])
        self.assertEqual(json.loads((Path(case["output"]) / "case.json").read_text())["condition_order"],
                         case["condition_order"])
        # An unknown ordering is refused at compile.
        self.pod["spec"].write_text(self.pod["spec"].read_text() + "condition_order: random\n")
        with self.assertRaisesRegex(CompileError, r"condition_order must be one of \['seeded', 'listed'\]"):
            compile_matrix(self.pod["spec"], self.tmp / "bad-order", roots=self.pod["roots"], benchmarks=["robodojo"])

    def test_every_case_re_verifies_the_lock_before_it_runs(self):
        lock = self.compile()
        first, second = lock["cases"][0]["case_id"], lock["cases"][1]["case_id"]
        from oeh_eval import matrix
        real = matrix.run_campaign

        def run_then_edit_adapter(*args, **kwargs):
            result = real(*args, **kwargs)
            deploy = self.pod["xpl"] / "policy/OEHEvalOEHInternalPolicy/deploy.yml"
            deploy.write_text(deploy.read_text() + "# edited between cases\n")
            return result

        with patch("oeh_eval.matrix.run_campaign", side_effect=run_then_edit_adapter):
            with self.assertRaisesRegex(LockError, "OEHEvalOEHInternalPolicy/deploy.yml"):
                run_matrix(self.out / "matrix.lock.json", cases=[first, second])
        self.assertEqual(len(self.calls()), 3)
        self.assertEqual(json.loads(self.progress().read_text())["state"], "failed")

    def test_run_stops_cleanly_resumes_without_rerunning_sealed_attempts_and_status_grid(self):
        lock = self.compile(roles=["pilot"])
        lock_path = self.out / "matrix.lock.json"
        case = lock["cases"][0]
        output = Path(case["output"])
        with patch.dict(os.environ, {"FAKE_SIGNAL_PARENT_ON": DIRECT}):
            self.assertEqual(run_matrix(lock_path), 130)
        self.assertEqual(self.calls(), [DIRECT])
        progress = json.loads(self.progress().read_text())
        self.assertEqual(progress["state"], "stopped")
        self.assertIn("SIGINT", progress["message"])
        self.assertEqual(progress["cases"][f"robodojo/{case['case_id']}"],
                         {DIRECT: "completed", FAST: "pending", HYBRID: "pending"})
        sealed = next((output / "attempts").iterdir())
        seal_before = sha_file(sealed / "seal.json")
        status = matrix_status(lock_path)
        self.assertEqual(status["rows"][0]["roles"], {"direct": "completed", "oeh_fast": "pending",
                                                     "oeh_hybrid": "pending"})
        self.assertEqual(status["counts"], {"completed": 1, "pending": 2})
        self.assertEqual(json.loads((output / "case.json").read_text())["condition_roles"],
                         {DIRECT: "direct", FAST: "oeh_fast", HYBRID: "oeh_hybrid"})
        with patch.dict(os.environ, {"FAKE_FAIL_CONDITION": HYBRID}):
            self.assertEqual(run_matrix(lock_path), 0)
        self.assertEqual(self.calls(), [DIRECT, FAST, HYBRID])  # the sealed direct attempt was reused
        self.assertEqual(sha_file(sealed / "seal.json"), seal_before)
        self.assertEqual(run_matrix(lock_path), 0)
        self.assertEqual(len(self.calls()), 3)
        grid = format_status(matrix_status(lock_path))
        self.assertIn("3 completed", grid)
        self.assertRegex(grid, r"robodojo\s+classify_objects__standard__g0__l0\s+pilot\s+completed\s+completed\s+completed")
        self.assertEqual(json.loads(self.progress().read_text())["state"], "finished")
        tables = build_tables([self.out], lock=lock_path)
        row = tables["benchmarks"]["robodojo"]["cases"][0]
        self.assertEqual(row["meta_source"], "case.json")
        self.assertEqual(row["domain"], "long-horizon")
        self.assertEqual([row["cells"][role]["outcome"] for role in ("direct", "oeh_fast", "oeh_hybrid")],
                         ["success", "success", "failure"])
        self.assertEqual(row["cells"]["oeh_hybrid"]["score"], 0.25)
        self.assertEqual(row["cells"]["oeh_hybrid"]["escalations"], {"periodic_review": 1})
        self.assertEqual((row["cells"]["oeh_hybrid"]["codex_calls"], row["cells"]["oeh_hybrid"]["codex_tokens"]),
                         (1, 13123))
        self.assertEqual(row["parity"]["status"], "matched")
        self.assertEqual(row["parity"]["runtime_config"], "compared")
        effective = json.loads((next(p for p in (output / "attempts").iterdir() if p.name.endswith(FAST))
                                / "runtime-config-policy.json").read_text())
        self.assertEqual(effective["constructor_args"]["openwam_root"], str(self.pod["xpl"] / "policy/OpenWAM/OpenWAM"))
        planned = [r for r in tables["benchmarks"]["robodojo"]["cases"] if r["in_plan"]]
        self.assertEqual(len(planned), 1)

    def test_a_stop_requested_before_any_launch_starts_no_attempt(self):
        self.compile(roles=["pilot"])
        from oeh_eval import campaign
        real, sent = campaign.campaign_report, []

        def report_with_signal(*args, **kwargs):
            if not sent:  # the signal lands while the campaign is still freezing and planning
                sent.append(os.kill(os.getpid(), signal.SIGINT))
            return real(*args, **kwargs)

        with patch("oeh_eval.campaign.campaign_report", side_effect=report_with_signal):
            self.assertEqual(run_matrix(self.out / "matrix.lock.json"), 130)
        self.assertEqual(self.calls(), [])
        self.assertEqual(json.loads(self.progress().read_text())["state"], "stopped")

    def runner(self, *args: str, sleep: float | None = None) -> subprocess.Popen:
        environment = {**os.environ, **({"FAKE_SLEEP_SECONDS": str(sleep)} if sleep else {})}
        return subprocess.Popen([sys.executable, "-m", "oeh_eval.cli", "matrix", "run", "--lock",
                                 str(self.out / "matrix.lock.json"), *args], env=environment,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def attempt_runners(self, case: dict) -> set[str]:
        runners = set()
        for attempt in (Path(case["output"]) / "attempts").iterdir():
            for line in (attempt / "events.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event["kind"] == "execution":
                    runners.add(event["payload"]["runner"]["runner_id"])
        return runners

    def test_a_runner_bound_to_a_gpu_runs_every_attempt_there_and_records_it(self):
        from oeh_eval import compute
        from oeh_eval.matrix import check_gpu_binding

        lock = self.compile(roles=["pilot"])
        case = lock["cases"][0]
        os.environ[compute.RUNNER_GPU_ENV] = "7"  # a stray export is never what a runner without --gpu runs on
        try:
            self.assertEqual(run_matrix(self.out / "matrix.lock.json", cases=[case["case_id"]], runner_id="pod-g1",
                                        gpu=1), 0)
            self.assertEqual(os.environ[compute.RUNNER_GPU_ENV], "7")
        finally:
            os.environ.pop(compute.RUNNER_GPU_ENV)
        self.assertEqual(set(case_statuses(case).values()), {"completed"})
        for attempt in (Path(case["output"]) / "attempts").iterdir():
            events = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
            execution = next(e["payload"] for e in events if e["kind"] == "execution")
            argv = next(e["payload"]["argv"] for e in events if e["kind"] == "run_started")
            self.assertEqual((execution["runner"]["runner_id"], execution["runner"]["gpu"]), ("pod-g1", 1))
            self.assertEqual((argv[argv.index("--env-gpu") + 1], argv[argv.index("--policy-gpu") + 1]), ("1", "1"))
        self.assertEqual(json.loads(self.progress("pod-g1").read_text())["runner"]["gpu"], 1)
        # Refused before any case runs: an index this host lacks, a negative one, an adapter that ignores the binding.
        two = {"gpu_model": "NVIDIA L40S", "driver_version": "580.126.09", "gpus": [{}, {}]}
        with self.assertRaisesRegex(ValueError, r"this host has 2 GPU\(s\), indices 0-1"):
            check_gpu_binding(lock, [case], 2, live=lambda: two)
        with self.assertRaisesRegex(ValueError, "must be a GPU index"):
            check_gpu_binding(lock, [case], -1, live=lambda: two)
        libero = {**lock, "benchmarks": {"libero": {"adapter": "libero"}}}
        with self.assertRaisesRegex(ValueError, r"\['libero'\] would still run on the lock's policy_gpu/env_gpu"):
            check_gpu_binding(libero, [{**case, "benchmark": "libero"}], 0, live=lambda: two)
        check_gpu_binding(lock, [case], 1, live=lambda: two)

    def test_two_runners_on_disjoint_shards_finish_in_parallel(self):
        lock = self.compile()
        first, second = self.runner("--runner-id", "pod-a", "--shard", "1/2"), \
            self.runner("--runner-id", "pod-b", "--shard", "2/2")
        for process in (first, second):
            _, stderr = process.communicate(timeout=300)
            self.assertEqual(process.returncode, 0, stderr)
        status = matrix_status(self.out / "matrix.lock.json")
        self.assertEqual(status["counts"], {"completed": 18})
        self.assertFalse(any(row["claim"] for row in status["rows"]))
        self.assertEqual(sorted(self.calls()), sorted([DIRECT, FAST, HYBRID] * 6))
        for position, case in enumerate(lock["cases"]):
            self.assertEqual(self.attempt_runners(case), {"pod-a" if position % 2 == 0 else "pod-b"})
            self.assertFalse((Path(case["output"]) / CLAIM).exists())
        for name in ("pod-a", "pod-b"):
            progress = json.loads(self.progress(name).read_text())
            self.assertEqual((progress["state"], progress["runner"]["runner_id"], progress["selection"]["shard"]),
                             ("finished", name, "1/2" if name == "pod-a" else "2/2"))
            self.assertEqual(len(progress["cases"]), 3)

    def test_an_overlapping_runner_skips_the_claimed_case_and_runs_the_rest(self):
        lock = self.compile(roles=["pilot", "real"])
        held, free = lock["cases"][0], lock["cases"][1]
        holder = self.runner("--runner-id", "pod-a", "--case", held["case_id"], sleep=1)
        claim = Path(held["output"]) / CLAIM
        for _ in range(200):
            if claim.exists():
                break
            time.sleep(0.05)
        self.assertEqual(json.loads(claim.read_text())["runner_id"], "pod-a")
        grid = format_status(matrix_status(self.out / "matrix.lock.json"))
        self.assertRegex(grid, rf"{held['case_id']}\s+\w+\s+\S+\s+\S+\s+\S+\s+pod-a on ")
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", cases=[held["case_id"], free["case_id"]],
                                    runner_id="pod-b"), 2)
        progress = json.loads(self.progress("pod-b").read_text())
        self.assertIn("claimed by pod-a on", progress["skipped"][f"robodojo/{held['case_id']}"])
        self.assertEqual(set(case_statuses(free).values()), {"completed"})
        _, stderr = holder.communicate(timeout=300)
        self.assertEqual(holder.returncode, 0, stderr)
        self.assertEqual(set(case_statuses(held).values()), {"completed"})
        self.assertEqual((self.attempt_runners(held), self.attempt_runners(free)), ({"pod-a"}, {"pod-b"}))

    def test_a_stale_claim_blocks_until_explicitly_released(self):
        lock = self.compile(roles=["pilot"])
        case = lock["cases"][0]
        claim = Path(case["output"]) / CLAIM
        claim.parent.mkdir(parents=True)
        sleeper = subprocess.Popen(["sleep", "60"])
        record = {"schema": "oeh.eval.matrix_claim.v1", "runner_id": "pod-z", "host": socket.gethostname(),
                  "pid": sleeper.pid, "started_at": "2026-09-24T00:00:00Z", "lock_sha": "x"}
        claim.write_text(json.dumps(record))
        try:
            status = matrix_status(self.out / "matrix.lock.json")
            self.assertEqual(status["rows"][0]["claim"]["runner_id"], "pod-z")
            self.assertIn("pod-z on", status["rows"][0]["claimed_by"])
            # A live holder on this host is never released, even when asked.
            self.assertEqual(run_matrix(self.out / "matrix.lock.json", release_stale_claims=True), 2)
            self.assertIn("live process on this host",
                          json.loads(self.progress().read_text())["skipped"][f"robodojo/{case['case_id']}"])
        finally:
            sleeper.kill()
            sleeper.wait()
        self.assertIn("(stale: that process is gone)", matrix_status(self.out / "matrix.lock.json")["rows"][0]["claimed_by"])
        self.assertEqual(run_matrix(self.out / "matrix.lock.json"), 2)  # never released automatically
        self.assertEqual(self.calls(), [])
        claim.write_text(json.dumps({**record, "host": "another-pod", "pid": 1}))
        self.assertEqual(run_matrix(self.out / "matrix.lock.json"), 2)
        # Another host's process cannot be checked from here: a claim its runner renewed recently is live, even when
        # asked to release stale claims (the flag used to take it as dead and stole live claims from other pods).
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", release_stale_claims=True), 2)
        self.assertIn("renewed", json.loads(self.progress().read_text())["skipped"][f"robodojo/{case['case_id']}"])
        self.assertEqual(self.calls(), [])
        silent = time.time() - CLAIM_STALE_SECONDS - 5  # no heartbeat for longer than the stale limit
        os.utime(claim, (silent, silent))
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", release_stale_claims=True), 0)
        released = list((Path(case["output"]) / "claims-released").iterdir())
        self.assertEqual([json.loads(path.read_text())["host"] for path in released], ["another-pod"])
        self.assertEqual(len(self.calls()), 3)
        self.assertFalse(claim.exists())

    def test_selection_by_shard_and_case_file(self):
        from oeh_eval.matrix import parse_shard, read_case_list, select_cases
        lock = self.compile()
        ids = [case["case_id"] for case in lock["cases"]]
        self.assertEqual([case["case_id"] for case in select_cases(lock, shard=(2, 3))], [ids[1], ids[4]])
        self.assertEqual(sorted(case["case_id"] for shard in ((1, 2), (2, 2)) for case in select_cases(lock, shard=shard)),
                         sorted(ids))
        listed = write(self.tmp / "cases.txt", f"# pod A\n{ids[2]}\n\n{ids[0]}  # pilot\n")
        self.assertEqual(read_case_list(listed), [ids[2], ids[0]])
        self.assertEqual([case["case_id"] for case in select_cases(lock, cases=read_case_list(listed))], [ids[0], ids[2]])
        with self.assertRaisesRegex(ValueError, "--shard must be i/n"):
            parse_shard("3/2")
        with self.assertRaisesRegex(ValueError, "matches no locked case"):
            select_cases(lock, cases=[ids[0]], shard=(2, 2))
        process = subprocess.run([sys.executable, "-m", "oeh_eval.cli", "matrix", "run", "--lock",
                                  str(self.out / "matrix.lock.json"), "--runner-id", "bad id"],
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 1)
        self.assertIn("--runner-id must be a safe id", process.stderr)

    def test_condition_filter_runs_only_that_condition(self):
        self.compile(roles=["pilot"])
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", conditions=["oeh_fast"]), 0)
        self.assertEqual(self.calls(), [FAST])
        self.assertEqual(run_matrix(self.out / "matrix.lock.json"), 0)
        self.assertEqual(sorted(self.calls()), sorted([FAST, DIRECT, HYBRID]))

    def test_a_provider_refusal_stops_the_run_before_the_next_case_and_a_rerun_resumes_it(self):
        # PROVIDER-REFUSAL (eval/cli review, P2): a spent API budget refuses every later call of the arm that uses it,
        # and the direct arm makes none, so nothing else would stop a bare `matrix run` from sealing every remaining
        # review attempt infrastructure. It stops once the refused attempt seals, before another case is claimed.
        lock = self.compile()
        lock_path = self.out / "matrix.lock.json"
        from oeh_eval import campaign, runtime_config
        real = campaign._run_command

        def spent_budget(command, *, cwd, env, timeout, log_path):
            if env["OEH_EVAL_CONDITION"] != FAST:
                return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            log_path.write_text("review teacher refused\n")
            with patch.dict(os.environ, {"OEH_EVAL_EVENTS": env["OEH_EVAL_EVENTS"]}):
                runtime_config.report_policy_fatal("review teacher refused: ...", provider_error={
                    "status": 429, "type": "insufficient_quota", "code": "project_spend_limit_exceeded"})
            return 1, None, 1.0

        with patch("oeh_eval.campaign._run_command", side_effect=spent_budget):
            self.assertEqual(run_matrix(lock_path), 3)
        first, second = (Path(case["output"]) for case in lock["cases"][:2])
        ran = sorted(path.name for path in (first / "attempts").iterdir())
        self.assertEqual(ran, sorted(f"oeheval-classify_objects-0-{role}" for role in (DIRECT, FAST)))
        self.assertFalse((second / "attempts").exists())  # never claimed
        progress = json.loads(self.progress().read_text())
        self.assertEqual(progress["state"], "stopped")
        self.assertTrue(progress["message"].endswith(
            "(HTTP 429, type insufficient_quota, code project_spend_limit_exceeded): raise the provider budget or "
            "fix the key, then resume with --rerun-infrastructure"), progress["message"])
        # A resume without the rerun is not stopped by the refusal already sealed: the other cases run, the refused
        # attempt stays infrastructure (excluded, INTERIM) until --rerun-infrastructure.
        self.assertEqual(run_matrix(lock_path), 0)
        self.assertTrue((second / "attempts").is_dir())
        self.assertEqual(run_matrix(lock_path, rerun_infrastructure=True), 0)  # the budget raised
        seal = json.loads((first / f"attempts/oeheval-classify_objects-0-{FAST}/seal.json").read_text())
        self.assertEqual(seal["status"], "completed")
        self.assertEqual([path.name.split(".")[0] for path in (first / "superseded-infra").iterdir()],
                         [f"oeheval-classify_objects-0-{FAST}"])

    def test_an_infrastructure_failure_is_rerun_only_when_asked_and_its_attempt_is_kept(self):
        # Review 2026-09-28 (R3): a sealed attempt of class infrastructure (here the host killed the runner, no
        # native result) is reused until `--rerun-infrastructure`, which moves it to superseded-infra/ (kept, and
        # listed by the tables' retry ledger) and runs it again; the other arms' sealed attempts stay.
        lock = self.compile(roles=["pilot"])
        lock_path = self.out / "matrix.lock.json"
        from oeh_eval import campaign
        real = campaign._run_command

        def oom_kill_fast(command, *, cwd, env, timeout, log_path):
            if env["OEH_EVAL_CONDITION"] == FAST:
                log_path.write_text("killed\n")
                return -9, None, 1.0
            return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)

        with patch("oeh_eval.campaign._run_command", side_effect=oom_kill_fast):
            self.assertEqual(run_matrix(lock_path), 0)
        output = Path(lock["cases"][0]["output"])
        seal = json.loads((output / f"attempts/oeheval-classify_objects-0-{FAST}/seal.json").read_text())
        self.assertEqual((seal["status"], seal["failure_class"]), ("aborted", "infrastructure"))
        before = {path.name: (path / "seal.json").read_bytes() for path in (output / "attempts").iterdir()}
        self.assertEqual(run_matrix(lock_path), 0)  # sealed: reused, not rerun
        self.assertEqual(sorted(self.calls()), sorted([DIRECT, HYBRID]))  # the killed run never reached the fake
        self.assertEqual(run_matrix(lock_path, rerun_infrastructure=True), 0)
        self.assertEqual(sorted(self.calls()), sorted([DIRECT, HYBRID, FAST]))
        moved = list((output / "superseded-infra").iterdir())
        self.assertEqual([path.name.split(".")[0] for path in moved], [f"oeheval-classify_objects-0-{FAST}"])
        self.assertEqual(set(matrix_status(lock_path)["rows"][0]["roles"].values()), {"completed"})
        after = {path.name: (path / "seal.json").read_bytes() for path in (output / "attempts").iterdir()}
        self.assertEqual({name for name in after if after[name] == before.get(name)},
                         {f"oeheval-classify_objects-0-{DIRECT}", f"oeheval-classify_objects-0-{HYBRID}"})

    def test_an_infrastructure_rerun_is_refused_on_a_mismatched_host(self):
        """Harness audit 2026-10-02 (COMP-2, reproduced in all three trees): the host check found no pending attempt,
        returned no problem, and only then did --rerun-infrastructure set the infrastructure seal aside, so a host on
        another driver reran it. The seal about to rerun now counts as remaining work."""
        lock = self.compile(roles=["pilot"])
        lock_path = self.out / "matrix.lock.json"
        from oeh_eval import campaign
        real = campaign._run_command

        def oom_kill_fast(command, *, cwd, env, timeout, log_path):
            if env["OEH_EVAL_CONDITION"] == FAST:
                log_path.write_text("killed\n")
                return -9, None, 1.0
            return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)

        with patch("oeh_eval.campaign._run_command", side_effect=oom_kill_fast):
            self.assertEqual(run_matrix(lock_path), 0)
        output, key = Path(lock["cases"][0]["output"]), f"robodojo/{lock['cases'][0]['case_id']}"
        host_record(self.pod["state"], "pod-b", "NVIDIA L40S, 570.133.20, 46068 MiB\n")
        with patch("socket.gethostname", return_value="pod-b"):
            self.assertEqual(run_matrix(lock_path), 0)  # nothing pending without the rerun: passed over
            self.assertEqual(run_matrix(lock_path, rerun_infrastructure=True), 2)
            reason = json.loads(self.progress("pod-b").read_text())["skipped"][key]
        self.assertIn("this host (pod-b) records NVIDIA L40S driver 570.133.20", reason)
        self.assertFalse((output / "superseded-infra").exists())
        seal = json.loads((output / f"attempts/oeheval-classify_objects-0-{FAST}/seal.json").read_text())
        self.assertEqual(seal["failure_class"], "infrastructure")

    def test_the_live_driver_must_match_as_well_as_the_pods_record(self):
        """COMP-1/COMP-2: the record is written once at pod setup; nvidia-smi asked now must agree with the lock."""
        lock = self.compile(roles=["pilot"])
        lock_path, key = self.out / "matrix.lock.json", f"robodojo/{lock['cases'][0]['case_id']}"
        from oeh_eval import compute
        moved = compute.parse_live("NVIDIA L40S, 570.133.20, 46068 MiB, GPU-1\n")
        with patch("oeh_eval.compute.live_gpu", return_value=moved):
            self.assertEqual(run_matrix(lock_path), 2)
        reason = next(iter(json.loads(path.read_text())["skipped"][key]
                           for path in (self.out / "progress").glob("*.json")))
        self.assertIn("nvidia-smi on this host", reason)
        self.assertIn("reports NVIDIA L40S driver 570.133.20 now, but the case is locked to NVIDIA L40S driver "
                      "580.159.04", reason)
        self.assertEqual(self.calls(), [])
        same = compute.parse_live("NVIDIA L40S, 580.159.04, 46068 MiB, GPU-1\n")
        with patch("oeh_eval.compute.live_gpu", return_value=same):
            self.assertEqual(run_matrix(lock_path), 0)
        attempt = next(Path(lock["cases"][0]["output"], "attempts").iterdir())
        execution = next(json.loads(line)["payload"] for line in (attempt / "events.jsonl").read_text().splitlines()
                         if json.loads(line)["kind"] == "execution")
        self.assertEqual(execution["compute"]["driver_version"], "580.159.04")  # each attempt keeps what it ran on

    def test_aborted_attempt_stays_unsealed_until_rerun_is_requested(self):
        lock = self.compile(roles=["pilot"])
        lock_path = self.out / "matrix.lock.json"
        from oeh_eval import campaign
        real = campaign._run_command

        def interrupt_fast(command, *, cwd, env, timeout, log_path):
            if env["OEH_EVAL_CONDITION"] == FAST:
                raise KeyboardInterrupt("SIGINT")
            return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)

        with patch("oeh_eval.campaign._run_command", side_effect=interrupt_fast):
            self.assertEqual(run_matrix(lock_path), 130)
        self.assertEqual(json.loads(self.progress().read_text())["state"], "interrupted")
        output = Path(lock["cases"][0]["output"])
        self.assertEqual(matrix_status(lock_path)["rows"][0]["roles"]["oeh_fast"], "unsealed")
        self.assertEqual(run_matrix(lock_path), 2)  # the case is skipped, never run over its unsealed attempt
        progress = json.loads(self.progress().read_text())
        self.assertEqual(progress["state"], "incomplete")
        self.assertIn("--rerun-interrupted", progress["skipped"]["robodojo/classify_objects__standard__g0__l0"])
        self.assertEqual(run_matrix(lock_path, rerun_interrupted=True), 0)
        moved = list((output / "interrupted").iterdir())
        self.assertEqual(len(moved), 1)
        self.assertTrue(moved[0].name.startswith(f"oeheval-classify_objects-0-{FAST}."))
        self.assertEqual(set(matrix_status(lock_path)["rows"][0]["roles"].values()), {"completed"})
        row = build_tables([self.out])["benchmarks"]["robodojo"]["cases"][0]
        self.assertEqual(len(row["interrupted_attempts"]), 1)

    def test_rerun_of_an_interrupted_attempt_never_reads_its_leftovers(self):
        lock = self.compile(roles=["pilot"])
        lock_path = self.out / "matrix.lock.json"
        from oeh_eval import campaign
        real = campaign._run_command

        def abort_after_native_result(command, *, cwd, env, timeout, log_path):
            result = real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)
            if env["OEH_EVAL_CONDITION"] == FAST:  # RoboDojo wrote _result.json; the abort lands during teardown
                raise KeyboardInterrupt("SIGINT")
            return result

        def crash_before_native_result(command, *, cwd, env, timeout, log_path):
            if env["OEH_EVAL_CONDITION"] == FAST:
                log_path.write_text("crashed before any native result\n")
                return 1, None, 1.0
            return real(command, cwd=cwd, env=env, timeout=timeout, log_path=log_path)

        with patch.dict(os.environ, {"FAKE_FAIL_CONDITION": FAST}), \
                patch("oeh_eval.campaign._run_command", side_effect=abort_after_native_result):
            self.assertEqual(run_matrix(lock_path), 130)
        stale = list((self.pod["robo"] / "eval_result").rglob("_result.json"))
        self.assertTrue(any(FAST in str(path) for path in stale))
        with patch("oeh_eval.campaign._run_command", side_effect=crash_before_native_result):
            self.assertEqual(run_matrix(lock_path, rerun_interrupted=True), 0)
        cell = build_tables([self.out])["benchmarks"]["robodojo"]["cases"][0]["cells"]["oeh_fast"]
        self.assertEqual((cell["status"], cell["native_success"], cell["score"]), ("aborted", None, None))
        output = Path(lock["cases"][0]["output"])
        interrupted = next((output / "interrupted").iterdir())
        runs = [json.loads(line)["payload"]["run_id"] for path in (interrupted, *(output / "attempts").iterdir())
                if path.name.startswith(f"oeheval-classify_objects-0-{FAST}")
                for line in (path / "events.jsonl").read_text().splitlines() if '"kind":"execution"' in line]
        self.assertEqual(len(set(runs)), 2)

    def test_compile_cases_from_locks_only_the_listed_cases(self):
        panel = json.loads((self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
        ids = [case["case_id"] for case in panel["benchmarks"]["robodojo"]["cases"]]
        lock = self.compile(case_ids=ids[1:2])
        self.assertEqual([case["case_id"] for case in lock["cases"]], ids[1:2])
        self.assertEqual(lock["case_ids"], ids[1:2])
        self.assertNotIn("case_ids", compile_matrix(self.pod["spec"], self.tmp / "all", roots=self.pod["roots"],
                                                    benchmarks=["robodojo"]))
        with self.assertRaisesRegex(CompileError, r"--cases-from names cases .*'no_such_case'"):
            compile_matrix(self.pod["spec"], self.tmp / "unknown", roots=self.pod["roots"], benchmarks=["robodojo"],
                           case_ids=[ids[0], "no_such_case"])

    def test_compile_fails_closed(self):
        template = self.pod["oeh"] / "python/oeh-policy/examples/openwam-fast.template.json"
        data = json.loads(template.read_text())
        template.write_text(json.dumps({**data, "reviewer": "FILL_REVIEWER_NAME"}))
        with self.assertRaisesRegex(CompileError, r"(?s)unresolved placeholders:.*fast\.(template|frozen)\.json: "
                                                  r"FILL_REVIEWER_NAME"):
            self.compile(roles=["pilot"])
        self.assertFalse((self.out / "matrix.lock.json").exists())
        with self.assertRaisesRegex(CompileError, "not empty"):
            self.compile(roles=["pilot"])
        template.write_text(json.dumps(data))
        spec = self.pod["spec"].read_text()
        self.pod["spec"].write_text(spec.replace(self.pod["heads"]["robodojo"], PINS["robodojo"]))
        with self.assertRaisesRegex(CompileError, "pinned ee67a14"):
            compile_matrix(self.pod["spec"], self.tmp / "pin-mismatch", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])
        self.pod["spec"].write_text(spec)
        with self.assertRaisesRegex(CompileError, "OpenWAM reference not found"):
            compile_matrix(self.pod["spec"], self.tmp / "no-reference", roots=self.pod["roots"], roles=["pilot"],
                           references={"robodojo": self.tmp / "missing-attempt"}, benchmarks=["robodojo"])
        # `policy.env` names the JSON key; the sealed condition spec holds `policy_env`, so no pair could match.
        # The adapter's own load now refuses the path first; either refusal names it.
        self.pod["spec"].write_text(spec.replace("policy.policy_env", "policy.env"))
        with self.assertRaisesRegex(CompileError, r"require_equal path 'policy.env' does not resolve|"
                                                  r"requires \['policy.env'\] equal.*could never match"):
            compile_matrix(self.pod["spec"], self.tmp / "unresolved-path", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])
        self.pod["spec"].write_text(spec)
        (self.pod["state"] / "pip-freeze-RoboDojo.txt").write_text("torch==2.7.0\n")
        with self.assertRaisesRegex(CompileError, "lists no .*isaacsim"):
            compile_matrix(self.pod["spec"], self.tmp / "no-simulator", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])

    def test_malformed_panel_and_config_end_in_clean_errors(self):
        panel_path = self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json"
        panel = json.loads(panel_path.read_text())
        del panel["benchmarks"]["robodojo"]["cases"][0]["runtime_task"]
        panel_path.write_text(json.dumps(panel))
        arguments = ["matrix", "compile", str(self.pod["spec"]), "--roles", "pilot", "--benchmarks", "robodojo",
                     "--root", f"oeh={self.pod['oeh']}", "--root", f"campaign={self.pod['campaign']}"]
        process = cli(*arguments, "--out", str(self.tmp / "malformed"))
        CliErrorTest.assertClean(self, process, "oeh-eval matrix compile:", "malformed panel case or spec block "
                                                                           "(KeyError: 'runtime_task')")
        panel["benchmarks"]["robodojo"]["cases"][0] = "classify_objects"
        panel_path.write_text(json.dumps(panel))
        CliErrorTest.assertClean(self, cli(*arguments, "--out", str(self.tmp / "not-a-case")),
                                 "oeh-eval matrix compile:", "benchmarks.robodojo.cases must be a list of mappings")
        config = write(self.tmp / "hand-edited.json", json.dumps({"schema": "oeh.eval.campaign.v2",
                                                                  "benchmark": "robodojo",
                                                                  "launch_environment": {"OPENWAM_ROOT": 5}}))
        CliErrorTest.assertClean(self, cli("run", "--config", str(config), "--output", str(self.tmp / "o")),
                                 "oeh-eval run:", "hand-edited.json")

    def spec_variant(self, name: str, change) -> Path:
        import yaml
        data = yaml.safe_load(self.pod["spec"].read_text())
        change(data)
        return write(self.tmp / f"{name}.json", json.dumps(data))

    def test_libero_cases_compile_into_configs_the_loader_and_its_preflight_accept(self):
        add_libero(self.pod)
        spec = self.spec_variant("libero", lambda data: data["benchmarks"]["libero"].update(first_decision_seconds=450))
        lock = compile_matrix(spec, self.out, roots=self.pod["roots"], benchmarks=["libero", "libero_plus"])
        panel = json.loads((self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
        self.assertEqual([case["case_id"] for case in lock["cases"]],
                         [case["case_id"] for name in ("libero", "libero_plus") for case in panel["benchmarks"][name]["cases"]])
        self.assertEqual({name: item["emitter"] for name, item in lock["benchmarks"].items()},
                         {"libero": "final", "libero_plus": "final"})
        for case in lock["cases"]:
            text = Path(case["config"]).read_text()
            self.assertNotIn("FILL_", text)
            config = LiberoConfig.load(Path(case["config"]))
            self.assertEqual((list(config.conditions), config.panel.case_id), ([DIRECT, FAST, HYBRID], case["case_id"]))
            self.assertEqual(dict(config.protocol), config._protocol_from_pinned())
            self.assert_accepted(case)  # under the case's launch environment, as matrix run launches it
            data = json.loads(text)
            fast, hybrid = data["conditions"][FAST], data["conditions"][HYBRID]
            for condition in (fast, hybrid):
                frozen = json.loads(Path(condition["configuration"]["policy_config"]).read_text())
                self.assertEqual(condition["configuration"]["configuration_ref"], frozen["configuration_sha256"])
                self.assertEqual((frozen["native"]["suite"], frozen["native"]["task_id"]),
                                 (data["benchmark_settings"]["suite"], data["benchmark_settings"]["task_id"]))
                # The spec's knob overrides the template default (300, the official request_timeout; the fixture
                # gives RoboDojo 40, inside its official client's 120 s).
                self.assertEqual(frozen.get("first_decision_seconds"),
                                 {"libero": 450, "robodojo": 40}.get(case["benchmark"], 300))
                if case["benchmark"] == "libero":
                    self.assertEqual(frozen["first_decision_seconds_source"],
                                     "matrix spec benchmarks.libero.first_decision_seconds")
            frozen = json.loads(Path(hybrid["configuration"]["policy_config"]).read_text())
            self.assertEqual(hybrid["configuration"]["codex_home"], str(self.pod["campaign"] / "codex-home"))
            self.assertEqual(data["launch_environment"], {"OEH_CODEX_HOME": str(self.pod["campaign"] / "codex-home"),
                                                          "PYTHONPATH": str(self.pod["oeh"] / "python/oeh-plugins")})
            self.assertEqual(hybrid["model"]["codex_weekly_quota_max_percent"], 85)
            self.assertNotIn("codex_weekly_quota_max_percent", fast["model"])
            self.assertEqual((frozen["mode"], frozen["brain"]["model"], frozen["brain"]["reasoning_effort"],
                              frozen["brain"]["max_calls"], frozen["decision_seconds"], frozen["escalation"]["control_hz"]),
                             ("hybrid", "gpt-6-sol", "high", 40, 18, 20))
            self.assertEqual(frozen["osc_controller"]["python"], hybrid["policy"]["eval_env"] + "/bin/python")
            self.assertEqual(hybrid["model"]["gpt_model_id"], "gpt-6-sol")
            self.assertEqual(json.loads(Path(fast["configuration"]["policy_config"]).read_text())["decision_seconds"], 300)
        plus = next(case for case in lock["cases"] if case["case_id"] == "libero_plus__background__4")
        settings = json.loads(Path(plus["config"]).read_text())["benchmark_settings"]
        self.assertEqual((settings["category"], settings["difficulty_level"], settings["protocol"]["seed"]),
                         ("Background Textures", 1, 10000))
        verify_lock(self.out / "matrix.lock.json")
        # A perturbed LIBERO-Plus name (camera, robot init, language) is locked on the files its loader opens.
        plus_root = self.pod["campaign"] / "LIBERO-plus/libero/libero"
        for case_id in ("libero_plus__robot_init__object__346", "libero_plus__language__10__1271",
                        "libero_plus__camera__goal__1095"):
            bddl, init = PLUS_PANEL_FILES[case_id]
            self.assertIn(str((plus_root / "bddl_files" / bddl).resolve()), lock["sources"])
            self.assertIn(str((plus_root / "init_files" / init).resolve()), lock["sources"])
        spec = self.spec_variant("libero-limit", lambda data: data["benchmarks"]["libero"].update(
            case_overrides={"libero_spatial__0__i0": {"native_step_limit": 500}}))
        with self.assertRaisesRegex(CompileError, "official per-suite max_steps 600"):
            compile_matrix(spec, self.tmp / "libero-limit", roots=self.pod["roots"], benchmarks=["libero"],
                           roles=["pilot"])

    def test_step_limit_override_runs_past_the_task_file_and_is_absent_by_default(self):
        robodojo = lambda data: data["benchmarks"]["robodojo"]
        plain = compile_matrix(self.pod["spec"], self.out, roots=self.pod["roots"], roles=["pilot"],
                               benchmarks=["robodojo"])
        spec = self.spec_variant("unlimited", lambda data: robodojo(data).update(
            step_limit_override={"steps": 3000, "safety_cap": 3000}))
        lock = compile_matrix(spec, self.tmp / "unlimited", roots=self.pod["roots"], roles=["pilot"],
                              benchmarks=["robodojo"])
        for before, after in zip(plain["cases"], lock["cases"]):
            old, new = (json.loads(Path(case["config"]).read_text()) for case in (before, after))
            for condition in old["conditions"]:
                self.assertNotIn("step_limit_override", old["conditions"][condition]["budgets"])
                budgets = new["conditions"][condition]["budgets"]
                self.assertEqual((budgets["native_step_limit"], budgets["step_limit_override"]), (3000, 3000))
            for item in after["policy_configs"].values():
                cfg = json.loads(Path(item["path"]).read_text())
                self.assertEqual(cfg["native_step_limit"], 3000)
                self.assertIn("step_limit_override 3000 (无行数上限, safety cap 3000); task file: robodojo",
                              cfg["native_step_limit_source"])
        for label, rule, error in (("over-cap", {"steps": 3001, "safety_cap": 3000}, "within safety_cap 3000"),
                                   ("no-cap", {"steps": 3000}, "must be"),
                                   ("zero", {"steps": 0, "safety_cap": 3000}, "positive integer")):
            spec = self.spec_variant(label, lambda data: robodojo(data).update(step_limit_override=rule))
            with self.assertRaisesRegex(CompileError, error):
                compile_matrix(spec, self.tmp / label, roots=self.pod["roots"], roles=["pilot"],
                               benchmarks=["robodojo"])

    def test_case_knobs_set_step_limits_and_first_decision_seconds(self):
        pilot = "classify_objects__standard__g0__l0"
        robodojo = lambda data: data["benchmarks"]["robodojo"]
        spec = self.spec_variant("agree", lambda data: robodojo(data).update(first_decision_seconds=40, case_overrides={
            pilot: {"native_step_limit": 1100, "first_decision_seconds": 41}}))
        lock = compile_matrix(spec, self.out, roots=self.pod["roots"], roles=["pilot", "real"],
                              benchmarks=["robodojo"])
        for case in lock["cases"]:
            for item in case["policy_configs"].values():
                cfg = json.loads(Path(item["path"]).read_text())
                self.assertEqual(cfg["first_decision_seconds"], 41 if case["case_id"] == pilot else 40)
                self.assertEqual(cfg["first_decision_seconds_source"],
                                 f"matrix spec benchmarks.robodojo.case_overrides.{pilot}.first_decision_seconds"
                                 if case["case_id"] == pilot else "matrix spec benchmarks.robodojo.first_decision_seconds")
                if case["case_id"] == pilot:
                    self.assertIn("matrix spec case_overrides (agrees with robodojo", cfg["native_step_limit_source"])
                    self.assertIn("classify_objects.py: 1100", cfg["native_step_limit_source"])
        for label, overrides, error in (
                ("disagree", {pilot: {"native_step_limit": 1000}}, "native_step_limit 1000 differs from robodojo"),
                ("unknown", {"no_such_case": {"first_decision_seconds": 10}}, "case_overrides name cases the panel"),
                ("bad-knob", {pilot: {"wall_seconds": 10}}, "may set only"),
                # hybrid: 4 x 18 + (42 - 18) + 15 = 111 s, past the 120 s RoboDojo's official client allows less 10 s
                ("too-slow", {pilot: {"first_decision_seconds": 42}},
                 r"hybrid: the OEH Model's first call may take 111 s .*more than the 120 s the official RoboDojo "
                 r"client allows one call .* minus 10 s"),
                # a first decision shorter than the later ones (review 2026-09-28, P0-A)
                ("below", {pilot: {"first_decision_seconds": 39}},
                 "fast: first_decision_seconds 39 is below decision_seconds 40")):
            spec = self.spec_variant(label, lambda data: robodojo(data).update(case_overrides=overrides))
            with self.assertRaisesRegex(CompileError, error):
                compile_matrix(spec, self.tmp / label, roots=self.pod["roots"], roles=["pilot"],
                               benchmarks=["robodojo"])
        task = self.pod["robo"] / "task/RoboDojo/tasks/classify_objects.py"
        task.write_text("class Task:\n    def __init__(self):\n        self.step_lim = LIMITS[self.name]\n")
        with self.assertRaisesRegex(CompileError, "found 0; set case_overrides"):
            compile_matrix(self.pod["spec"], self.tmp / "no-literal", roots=self.pod["roots"], roles=["pilot"],
                           benchmarks=["robodojo"])
        spec = self.spec_variant("stand-in", lambda data: robodojo(data).update(
            case_overrides={pilot: {"native_step_limit": 1050}}))
        lock = compile_matrix(spec, self.tmp / "stand-in", roots=self.pod["roots"], roles=["pilot"],
                              benchmarks=["robodojo"])
        config = json.loads(Path(lock["cases"][0]["config"]).read_text())
        self.assertEqual({c["budgets"]["native_step_limit"] for c in config["conditions"].values()}, {1050})
        frozen = json.loads(Path(lock["cases"][0]["policy_configs"]["oeh_fast"]["path"]).read_text())
        self.assertEqual((frozen["native_step_limit"], frozen["native_step_limit_source"]),
                         (1050, "matrix spec case_overrides"))

    def test_every_benchmark_compiles_into_configs_their_loaders_freezes_and_preflights_accept(self):
        """The example spec, all four benchmarks and both roles, on the fixture pod."""
        add_libero(self.pod)
        self.robotwin()
        lock = compile_matrix(self.pod["spec"], self.out, roots=self.pod["roots"])
        panel = json.loads((self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())
        self.assertEqual([(case["benchmark"], case["case_id"]) for case in lock["cases"]],
                         [(name, case["case_id"]) for name in ("robodojo", "libero", "libero_plus", "robotwin")
                          for case in panel["benchmarks"][name]["cases"]])
        self.assertEqual({item["emitter"] for item in lock["benchmarks"].values()}, {"final"})
        self.assertEqual(PROVISIONAL, frozenset())
        home = str(self.pod["campaign"] / "codex-home")
        hybrids = {}
        for case in lock["cases"]:
            self.assert_accepted(case)
            data = json.loads(Path(case["config"]).read_text())
            # Every benchmark's policy launch carries the plugin host on PYTHONPATH (oeh_policy imports oeh_plugins); the
            # example spec names no PYTHONPATH of its own.
            self.assertEqual(data["launch_environment"],
                             {"OEH_CODEX_HOME": home, "PYTHONPATH": str(self.pod["oeh"] / "python/oeh-plugins")})
            hybrid = data["conditions"][HYBRID]
            self.assertEqual(hybrid["model"]["codex_weekly_quota_max_percent"], 85)
            self.assertEqual({c["budgets"]["wall_seconds"] for c in data["conditions"].values()}, {10800})
            for role, item in case["policy_configs"].items():
                frozen = json.loads(Path(item["path"]).read_text())
                self.assertEqual(frozen["wall_seconds"], 10800, (case["case_id"], role))  # the attempt wall
                # The episode's first decision (the VLA's warm-up) gets 300 s, RoboDojo's 40 s in the fixture (its
                # official client cuts a call at 120 s); absent, decision_seconds.
                self.assertEqual(frozen.get("first_decision_seconds", frozen["decision_seconds"]),
                                 40 if case["benchmark"] == "robodojo" else 300, (case["case_id"], role))
            cfg = json.loads(Path(case["policy_configs"]["oeh_hybrid"]["path"]).read_text())
            hybrids[case["benchmark"]] = cfg
            if case["benchmark"] != "robodojo":
                self.assertEqual(hybrid["configuration"]["codex_home"], home)
        # Condition 3 is one brain with one decision limit and one set of thresholds; only control_hz differs.
        self.assertEqual({(cfg["decision_seconds"], cfg["brain"]["model"], cfg["brain"]["max_calls"],
                           cfg["brain"]["max_tokens"]) for cfg in hybrids.values()}, {(18, "gpt-6-sol", 40, 2048)})
        self.assertEqual({json.dumps({k: v for k, v in cfg["escalation"].items()
                                      if k not in ("control_hz", "control_hz_source")}, sort_keys=True)
                          for cfg in hybrids.values()}, {json.dumps({"review_period_s": 15, "cooldown_s": 5,
                                                                     "stall_window_s": 2, "stall_min_travel_m": 0.01,
                                                                     "stall_gripper_reversals": 3}, sort_keys=True)})
        self.assertEqual({name: cfg["escalation"]["control_hz"] for name, cfg in hybrids.items()},
                         {"robodojo": 25, "libero": 20, "libero_plus": 20, "robotwin": 250 / 15})
        verify_lock(self.out / "matrix.lock.json")

    def test_robotwin_cases_carry_the_pinned_settings_the_panel_case_and_frozen_oeh_configs(self):
        self.robotwin()
        lock = self.compile(benchmarks=["robotwin"])
        robotwin, xpl = self.pod["campaign"] / "RoboTwin", self.pod["xpl"] / "policy/OpenWAM/OpenWAM"
        checkpoint = self.pod["campaign"] / "checkpoints/OpenWAM-Alpha-Sim-RoboTwin-Full"
        weights = checkpoint / "checkpoint_step_118655.safetensors"
        fingerprint_path = self.pod["campaign"] / "robotwin-asset-fingerprint.json"
        panel = {case["case_id"]: case for case in json.loads(
            (self.pod["oeh"] / "python/oeh-eval/examples/task-panel.json").read_text())["benchmarks"]["robotwin"]["cases"]}
        for case in lock["cases"]:
            data, entry = json.loads(Path(case["config"]).read_text()), panel[case["case_id"]]
            settings = data["benchmark_settings"]
            self.assertEqual((data["benchmark_root"], data["openwam_root"], data["seeds"]),
                             (str(robotwin), str(xpl), [entry["seed"]]))
            self.assertEqual(settings, {
                "task_name": entry["task_name"], "task_config": entry["task_config"], "instruction_type": "unseen",
                "source_commit": self.pod["heads"]["robotwin"], "native_step_limit": entry["native_step_limit"],
                "test_num": 1, "planner_fallback": False, "client_prefix": [],
                "camera": {"head_camera_type": "D435", "wrist_camera_type": "D435", "collect_head_camera": True,
                           "collect_wrist_camera": True, "head": {"fovy": 37, "w": 320, "h": 240},
                           "wrist": {"fovy": 37, "w": 320, "h": 240}}})
            self.assertEqual(data["assets"], {str(fingerprint_path): sha_file(fingerprint_path)})
            direct, fast, hybrid = (data["conditions"][key] for key in (DIRECT, FAST, HYBRID))
            for condition in (direct, fast, hybrid):
                self.assertEqual(condition["policy"]["dir"], str(xpl / "benchmarks/robotwin"))
                self.assertEqual(condition["policy"]["eval_env"], str(self.pod["campaign"] / "envs/robotwin"))
                self.assertEqual(condition["budgets"], {"max_chunk_steps": 1, "wall_seconds": 10800,
                                                        "server_ready_seconds": 1800})
                self.assertEqual(condition["compute"]["simulator_version"], "RoboTwin SAPIEN (sapien 3.0.0b1)")
                self.assertEqual(condition["compute"]["sim_env_identity"],
                                 "pip-freeze-sha256:" + sha_file(self.pod["state"] / "pip-freeze-robotwin.txt"))
                self.assertEqual(condition["model"]["checkpoint_sha256"],
                                 hashlib.sha256(sha_file(weights).encode()).hexdigest())  # the weight set
            self.assertNotIn("gpt_model_id", fast["model"])
            self.assertEqual((hybrid["model"]["gpt_model_id"], hybrid["model"]["gpt_provider"]),
                             ("gpt-6-sol", "codex 0.155.1 (codex exec, reasoning high)"))
            for role, condition in (("oeh_fast", fast), ("oeh_hybrid", hybrid)):
                path = Path(condition["configuration"]["policy_config"])
                self.assertEqual(condition["configuration"]["configuration_ref"], sha_file(path))  # what preflight hashes
                frozen = json.loads(path.read_text())
                native = frozen["robotwin"]
                self.assertEqual({key: native[key] for key in ("task_name", "task_config", "instruction_type", "seed",
                                                               "root", "openwam_root", "checkpoint_file")},
                                 {"task_name": entry["task_name"], "task_config": entry["task_config"],
                                  "instruction_type": "unseen", "seed": entry["seed"], "root": str(robotwin),
                                  "openwam_root": str(xpl), "checkpoint_file": str(weights)})
                self.assertEqual((frozen["native_step_limit"], frozen["checkpoint_sha256"]),
                                 (entry["native_step_limit"], sha_file(weights)))
                self.assertIn(f"task_config/_eval_step_limit.yml {entry['task_name']}: {entry['native_step_limit']}",
                              frozen["native_step_limit_source"])
                self.assertTrue(Path(frozen["output"]).is_absolute())
            fast_cfg = json.loads(Path(fast["configuration"]["policy_config"]).read_text())
            hybrid_cfg = json.loads(Path(hybrid["configuration"]["policy_config"]).read_text())
            self.assertEqual((fast_cfg["decision_seconds"], hybrid_cfg["decision_seconds"],
                              hybrid_cfg["first_decision_seconds"]), (300, 18, 300))
            self.assertEqual(hybrid_cfg["brain"]["provider_declaration"]["env"], "OEH_CODEX_HOME")
            for key in ("left_xyz_bounds", "right_xyz_bounds"):  # derived from the pinned files at freeze
                self.assertEqual(len(hybrid_cfg["primitives"][key]), 3)
            self.assertIn("oeh_policy.robotwin_bounds v1", hybrid_cfg["primitives"]["bounds_source"])
            self.assertEqual(hybrid["configuration"]["codex_home"], data["launch_environment"]["OEH_CODEX_HOME"])
        with applied(launch_environment(Path(lock["cases"][0]["config"]))), \
                patch.dict(os.environ, {"OEH_CODEX_HOME": str(self.tmp)}):  # a gate probing another login
            config = load_config(Path(lock["cases"][0]["config"]))
            plan = AttemptPlan("a", config.split, config.scenario(config.seeds[0], HYBRID), config.conditions[HYBRID],
                               self.tmp / "a")
            self.assertTrue(any("quota gate probes" in issue for issue in config.make_scenario().preflight(plan)))
        verify_lock(self.out / "matrix.lock.json")

    def test_robotwin_compile_refuses_what_the_pinned_checkout_contradicts(self):
        self.robotwin()
        pilot = "stack_bowls_two__demo_clean__s0"
        spec = self.spec_variant("limit", lambda data: data["benchmarks"]["robotwin"].update(
            case_overrides={pilot: {"native_step_limit": 800}}))
        with self.assertRaisesRegex(CompileError, "case_overrides native_step_limit 800 differs from the pinned "
                                                  "step limit: RoboTwin .* task_config/_eval_step_limit.yml "
                                                  "stack_bowls_two: 900"):
            compile_matrix(spec, self.tmp / "limit", roots=self.pod["roots"], benchmarks=["robotwin"], roles=["pilot"])
        spec = self.spec_variant("warm-up", lambda data: data["benchmarks"]["robotwin"].update(
            case_overrides={pilot: {"first_decision_seconds": 450}}))
        with self.assertRaisesRegex(CompileError, "fast: first_decision_seconds 450 exceeds the official RoboTwin "
                                                  "client's request_timeout 300"):
            compile_matrix(spec, self.tmp / "warm-up", roots=self.pod["roots"], benchmarks=["robotwin"],
                           roles=["pilot"])
        other = self.tmp / "elsewhere-assets"
        write(other / "fixture.txt", "not this checkout's assets\n")
        fingerprint(self.pod["campaign"] / "robotwin-asset-fingerprint.json", other)
        with self.assertRaisesRegex(CompileError, "fingerprints no .*RoboTwin/assets; run ops/fingerprint_assets.py"):
            self.compile(benchmarks=["robotwin"], roles=["pilot"])
        fingerprint(self.pod["campaign"] / "robotwin-asset-fingerprint.json", self.pod["campaign"] / "RoboTwin/assets")
        spare = self.pod["campaign"] / "checkpoints/OpenWAM-Alpha-Sim-RoboTwin-Full/checkpoint_step_1.safetensors"
        write(spare, b"a second weight file")
        with self.assertRaisesRegex(CompileError, "must hold exactly one checkpoint_step_\\*.safetensors"):
            compile_matrix(self.pod["spec"], self.tmp / "two-weights", roots=self.pod["roots"],
                           benchmarks=["robotwin"], roles=["pilot"])

    def test_compile_refuses_a_hybrid_whose_brain_limit_escalation_or_wall_differs_from_the_spec(self):
        self.robotwin()
        real = robotwin_provider.freeze  # RoboTwin's freezer is its bench row's; the drift is patched in there
        for label, drift, error in (
                ("limit", {"decision_seconds": 300}, "oeh_hybrid: decision_seconds 300 is not the slow brain's limit "
                                                     "brain.decision_seconds 18"),
                ("review", {"escalation": "review_period_s"}, "oeh_hybrid: escalation .* is not the spec's"),
                ("wall", {"wall_seconds": 7200}, "the frozen OEH config's wall_seconds 7200 is not the campaign "
                                                 "attempt wall 10800")):
            def drifting(template, output, python, drift=drift):
                result = real(template, output, python)
                data = json.loads(output.read_text())
                if data["mode"] == "hybrid":  # a template or freezer that departs from the spec after the fill
                    if drift.get("escalation"):
                        data["escalation"][drift["escalation"]] = 30
                    else:
                        data.update(drift)
                    output.write_text(json.dumps(data))
                return result
            with patch.object(robotwin_provider, "freeze", drifting):
                with self.assertRaisesRegex(CompileError, error):
                    compile_matrix(self.pod["spec"], self.tmp / label, roots=self.pod["roots"],
                                   benchmarks=["robotwin"], roles=["pilot"])

    @unittest.skipUnless(os.environ.get("OEH_TEST_ROBOTWIN_ROOT") and os.environ.get("OEH_TEST_OPENWAM_ROOT"),
                         "set OEH_TEST_ROBOTWIN_ROOT (RoboTwin 0aeea2d with its aloha-agilex assets) and "
                         "OEH_TEST_OPENWAM_ROOT (XPolicyLab fa431ec's OpenWAM)")
    def test_robotwin_panel_compiles_against_the_pinned_checkouts(self):
        """Every panel case on the real pinned RoboTwin and OpenWAM trees: step limits, cameras, task modules and
        the workspace bounds derived from the pinned files, at the real 0aeea2d commit (nothing patched)."""
        root = Path(os.environ["OEH_TEST_ROBOTWIN_ROOT"]).resolve()
        openwam = Path(os.environ["OEH_TEST_OPENWAM_ROOT"]).resolve()
        xpolicylab = Path(subprocess.check_output(["git", "-C", str(openwam), "rev-parse", "--show-toplevel"],
                                                  text=True).strip())
        if not (root / "assets/embodiments/aloha-agilex/config.yml").is_file():
            self.skipTest("the pinned RoboTwin checkout lacks its downloaded aloha-agilex assets")
        add_robotwin(self.pod)  # envs, checkpoint and state; the checkout itself is the pinned one
        fingerprint(self.pod["campaign"] / "robotwin-asset-fingerprint.json", root / "assets")
        heads = {key: subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
                 for key, path in (("robotwin", root), ("xpolicylab", xpolicylab))}
        self.assertEqual(heads, {key: PINS[key] for key in heads})
        identity = json.loads((self.pod["state"] / "oeh-identity.json").read_text())
        identity.update(robotwin={"root": str(root), "head": heads["robotwin"]},
                        xpolicylab={"root": str(xpolicylab), "head": heads["xpolicylab"]})
        (self.pod["state"] / "oeh-identity.json").write_text(json.dumps(identity))
        spec = self.spec_variant("pinned", lambda data: data["benchmarks"]["robotwin"].update(
            root=str(root), openwam_root=str(openwam), pins={key: PINS[key] for key in ("robotwin", "xpolicylab")}))
        lock = compile_matrix(spec, self.out, roots=self.pod["roots"], benchmarks=["robotwin"])
        self.assertEqual(len(lock["cases"]), 6)
        for case in lock["cases"]:
            self.assert_accepted(case)
            hybrid = json.loads(Path(case["policy_configs"]["oeh_hybrid"]["path"]).read_text())
            self.assertEqual(hybrid["robotwin"]["source_commit"], PINS["robotwin"])
            self.assertIn(f"envs/{hybrid['robotwin']['task_name']}.py sha256=", hybrid["primitives"]["bounds_source"])


def cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "oeh_eval.cli", *args], capture_output=True, text=True, env=env)


class InfrastructureRerunLimitTest(unittest.TestCase):
    def test_a_rerun_limit_keeps_an_attempt_set_aside_that_often_sealed(self):
        from oeh_eval.matrix import _infrastructure_attempts, infrastructure_reruns
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            for name in ("oeheval-t-1-direct", "oeheval-t-1-review", "oeheval-t-1-other"):
                write(case / "attempts" / name / "seal.json",
                      json.dumps({"status": "preflight_failed", "failure_class": "infrastructure"}))
            for stamp in ("2026-10-07T060000Z", "2026-10-07T070000Z"):
                (case / "superseded-infra" / f"oeheval-t-1-review.{stamp}").mkdir(parents=True)
            (case / "superseded-infra" / "oeheval-t-1-direct.2026-10-07T060000Z").mkdir()
            self.assertEqual(infrastructure_reruns(case / "attempts" / "oeheval-t-1-review"), 2)
            self.assertEqual(infrastructure_reruns(case / "attempts" / "oeheval-t-1-other"), 0)
            names = lambda limit: [path.name for path in _infrastructure_attempts(case, limit)]
            self.assertEqual(names(None), ["oeheval-t-1-direct", "oeheval-t-1-other", "oeheval-t-1-review"])
            self.assertEqual(names(2), ["oeheval-t-1-direct", "oeheval-t-1-other"])
            self.assertEqual(names(1), ["oeheval-t-1-other"])
            self.assertEqual(names(0), [])
            # A continuation (study.continues) counts the tries the studies it continues lost on the same attempt.
            prior = lambda limit, tries: [path.name for path in _infrastructure_attempts(case, limit, tries)]
            self.assertEqual(prior(2, {"oeheval-t-1-direct": 1}), ["oeheval-t-1-other"])
            self.assertEqual(prior(2, {"oeheval-t-1-other": 1}), ["oeheval-t-1-direct", "oeheval-t-1-other"])
            self.assertEqual(prior(2, {"oeheval-t-1-other": 2}), ["oeheval-t-1-direct"])


class CliErrorTest(unittest.TestCase):
    """Operator mistakes end with one clean message and exit 1, never a traceback."""

    def assertClean(self, process: subprocess.CompletedProcess, prefix: str, text: str) -> None:
        self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
        self.assertNotIn("Traceback", process.stderr)
        self.assertIn(prefix, process.stderr)
        self.assertIn(text, process.stderr)

    def test_missing_roots_bad_yaml_and_malformed_specs(self):
        import yaml
        with tempfile.TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            self.assertClean(cli("tables", "--campaigns", str(tmp / "missing"), "--out", str(tmp / "out")),
                             "oeh-eval tables:", "campaign root not found")
            self.assertClean(cli("matrix", "status", "--lock", str(tmp / "missing.lock.json")),
                             "oeh-eval matrix status:", "missing.lock.json")
            bad = write(tmp / "bad.yaml", "schema: oeh.eval.matrix.v1\nroots: [unclosed\n")
            self.assertClean(cli("matrix", "compile", str(bad), "--out", str(tmp / "m")),
                             "oeh-eval matrix compile:", "not valid YAML")
            base = yaml.safe_load(EXAMPLE.read_text())
            for label, change, text in (
                    ("conditions", lambda s: s.update(conditions=[1, 2, 3]), "conditions must be a list of mappings"),
                    ("launch", lambda s: s["benchmarks"]["robodojo"].update(launch_environment={"OPENWAM_ROOT": 5}),
                     "launch_environment must map variable names to strings"),
                    ("block", lambda s: s["benchmarks"].update(robodojo=[1]), "benchmarks.robodojo must be a mapping"),
                    ("calls", lambda s: s["brain"].update(max_calls="40"), "brain.max_calls must be a positive integer"),
                    ("roots", lambda s: s.update(roots=["/workspace"]), "roots must map root names to paths")):
                spec = json.loads(json.dumps(base))
                change(spec)
                path = write(tmp / f"{label}.json", json.dumps(spec))
                self.assertClean(cli("matrix", "compile", str(path), "--out", str(tmp / f"m-{label}")),
                                 "oeh-eval matrix compile:", text)


class SpecTest(unittest.TestCase):
    def test_freeze_versions_reads_pins_urls_and_editables(self):
        versions = freeze_versions("A_b.c==1.0\nnvidia-curobo @ file:///x\n-e git+https://h/r@abc#egg=Open_WAM\n# c\n")
        self.assertEqual(versions, {"a-b-c": "1.0", "nvidia-curobo": "@ file:///x",
                                    "open-wam": "editable git+https://h/r@abc"})

    def test_example_spec_declares_four_benchmarks_and_the_frozen_brain(self):
        from oeh_eval.matrix import load_spec
        spec = load_spec(EXAMPLE)
        self.assertEqual(list(spec["benchmarks"]), ["robodojo", "libero", "libero_plus", "robotwin"])
        self.assertEqual({key: spec["brain"][key] for key in ("provider", "model", "reasoning_effort", "max_calls",
                                                             "max_tokens", "decision_seconds")},
                         {"provider": "codex", "model": "gpt-6-sol", "reasoning_effort": "high", "max_calls": 40,
                          "max_tokens": 2048, "decision_seconds": 180})
        self.assertEqual(spec["benchmarks"]["robodojo"]["root"], "/workspace/oeh-campaign/RoboDojo")
        self.assertEqual([item["role"] for item in spec["conditions"]], ["direct", "oeh_fast", "oeh_hybrid"])

    def test_spec_rejects_unknown_keys_and_roots(self):
        from oeh_eval.matrix import load_spec
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "spec.yaml"
            path.write_text(EXAMPLE.read_text().replace("    sim_env: RoboDojo", "    sim_envv: RoboDojo"))
            with self.assertRaisesRegex(CompileError, "missing \\['sim_env'\\]"):
                load_spec(path)
            path.write_text(EXAMPLE.read_text().replace("state: ${campaign}/state", "state: ${pod}/state"))
            with self.assertRaisesRegex(CompileError, "unknown root"):
                load_spec(path)
            with self.assertRaisesRegex(CompileError, "does not declare"):
                load_spec(EXAMPLE, {"elsewhere": "/tmp"})


class ClaimHeartbeatTest(unittest.TestCase):
    """A running case renews its own claim, so runners on other hosts can tell a live claim from a dead one."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.case = {"output": self.temp.name, "benchmark": "robodojo", "case_id": "c"}
        self.claim = Path(self.temp.name) / CLAIM
        self.runner = {"runner_id": "pod-a", "host": socket.gethostname(), "pid": os.getpid()}

    def tearDown(self):
        self.temp.cleanup()

    def write_claim(self, runner):
        self.claim.write_text(json.dumps({"schema": "oeh.eval.matrix_claim.v1", **runner}))
        old = time.time() - 3600
        os.utime(self.claim, (old, old))

    def test_the_holder_renews_its_claim_while_the_case_runs(self):
        self.write_claim(self.runner)
        with _claim_heartbeat(self.case, self.runner, interval=0.05):
            time.sleep(0.3)
        self.assertLess(time.time() - self.claim.stat().st_mtime, 5)

    def test_a_claim_unreadable_for_one_beat_is_still_renewed_after(self):
        # Harness audit COMP-5: one failed read on the shared volume used to stop the renewals for good, so after
        # CLAIM_STALE_SECONDS another pod's --release-stale-claims could set the claim aside and run the case twice.
        self.write_claim(self.runner)
        real, failed = Path.read_text, []

        def flaky(path, *args, **kwargs):
            if path == self.claim and not failed:
                failed.append(path)
                raise OSError("Stale file handle")
            return real(path, *args, **kwargs)

        with patch.object(Path, "read_text", flaky):
            with _claim_heartbeat(self.case, self.runner, interval=0.05):
                time.sleep(0.4)
        self.assertEqual(failed, [self.claim])
        self.assertLess(time.time() - self.claim.stat().st_mtime, 5)

    def test_a_claim_held_by_another_runner_is_never_renewed(self):
        self.write_claim({**self.runner, "runner_id": "pod-b"})
        with _claim_heartbeat(self.case, self.runner, interval=0.05):
            time.sleep(0.3)
        self.assertGreater(time.time() - self.claim.stat().st_mtime, 3000)


if __name__ == "__main__":
    unittest.main()
