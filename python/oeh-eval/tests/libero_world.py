"""A fake pod layout for LIBERO campaign tests: real pinned loop, stub simulator, fake model.

The OpenWAM checkout holds the unmodified pinned `benchmarks/` loop and
`configs/deploy.yaml` (fixtures/openwam_fa431ec) plus a fake
`openwam/deploy/server.py`; the benchmark checkout holds a stub `libero` package
with a task map, BDDL and init-state files. Both are git repositories, as on the pod.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from oeh_eval.libero import plus_init_states_file
from oeh_eval.record import sha_file

FIXTURES = Path(__file__).parent / "fixtures"
PINNED = FIXTURES / "openwam_fa431ec"
FAKES = FIXTURES / "libero_fakes"
POLICY_EXAMPLES = Path(__file__).resolve().parents[2] / "oeh-policy/examples"
# oeh-policy's copy of robosuite 1.4.0 controllers/config/osc_pose.json (what LIBERO's ControlEnv loads).
ROBOSUITE_FIXTURE = Path(__file__).resolve().parents[2] / "oeh-policy/tests/fixtures/robosuite-1.4.0"

SPATIAL = ["pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
           "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate"]
PLUS_SPATIAL = [SPATIAL[0] + f"_table_{n}" for n in (1, 10, 12, 13, 14)]
CASES = {
    "libero": {"case_id": "libero_spatial__0__i3", "role": "pilot", "domain": "spatial",
               "suite": "libero_spatial", "task_id": 0, "task_name": SPATIAL[0], "init_state_index": 3,
               "seed": 42, "max_steps": 600},
    "libero_plus": {"case_id": "libero_plus__background__4", "role": "pilot", "domain": "Background Textures",
                    "category": "Background Textures", "difficulty_level": 1, "suite": "libero_spatial",
                    "task_id": 4, "task_name": PLUS_SPATIAL[4], "base_task": SPATIAL[0], "init_state_index": 0,
                    "seed": 10000, "num_trials": 1, "max_steps": 600},
}
PROTOCOL = {"num_trials": 1, "max_steps": 600, "settle_steps": 30, "settle_action": [0, 0, 0, 0, 0, 0, -1],
            "camera_height": 256, "camera_width": 256, "head_camera_key": "agentview_image",
            "left_wrist_camera_key": "robot0_eye_in_hand_image", "right_wrist_camera_key": None,
            "image_transform": "rotate_180", "action_mode": "eef", "send_state": True, "state_dim": 10,
            "action_indices": None, "action_clip": None, "reseed_each_trial": False,
            "fail_on_incomplete": False, "debug": False}
SEED = {"libero": (42, "environment"), "libero_plus": (10000, "official_global")}
# The files LIBERO-Plus 4976dc3 opens for each panel case (bddl_files/, init_files/), checked against the pinned
# checkout: every path below exists there, the perturbed full names (<task_name>.bddl for a _view_ name) do not.
PLUS_PANEL_FILES = {
    "libero_plus__background__4": (
        "libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_table_14.bddl",
        "libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.pruned_init"),
    "libero_plus__robot_init__object__346": (
        "libero_object/pick_up_the_salad_dressing_and_place_it_in_the_basket.bddl",
        "libero_object/pick_up_the_salad_dressing_and_place_it_in_the_basket.pruned_init"),
    "libero_plus__language__10__1271": (
        "libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_"
        "right_plate_language_20.bddl",
        "libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_"
        "right_plate.pruned_init"),
    "libero_plus__camera__goal__1095": (
        "libero_goal/put_the_wine_bottle_on_the_rack.bddl",
        "libero_goal/put_the_wine_bottle_on_the_rack.pruned_init"),
    "libero_plus__layout__spatial__1815": (
        "libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_add_18.bddl",
        "libero_newobj/libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_"
        "the_plate_add_18.pruned_init"),
    "libero_plus__light__10__2247": (
        "libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_light_11.bddl",
        "libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.pruned_init"),
}
FLAGS = {"denoise_steps": 10, "denoise_mode": "sync", "inference_mode": "sync", "inference_horizon": 10}
DIRECT_EVIDENCE = ["native_result", "initial_observation", "proposed_actions", "runner_log"]
OEH_EVIDENCE = DIRECT_EVIDENCE + ["executed_actions", "oeh_admission", "oeh_receipt"]


def git_commit(root: Path) -> str:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=OEH Eval Test", "-c",
                    "user.email=test@example.invalid", "commit", "-qm", "fixture"], check=True)
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def env_prefix() -> Path:
    return Path(sys.executable).parent.parent


def make_sim_env(root: Path) -> Path:
    """A LIBERO simulator env stand-in: a real interpreter whose path also holds robosuite 1.4.0's
    controller config, so the OSC-scale freeze locates it exactly as on the pod."""
    real = Path(os.environ["OEH_TEST_SIM_PREFIX"]) / "bin/python" if os.environ.get("OEH_TEST_SIM_PREFIX") \
        else Path(sys.executable)
    site = root / "sim-site"
    shutil.copytree(ROBOSUITE_FIXTURE, site / "robosuite")
    (site / "robosuite/__init__.py").write_text("raise ImportError('fixture: robosuite is located, never imported')\n")
    (site / "robosuite-1.4.0.dist-info").mkdir()
    (site / "robosuite-1.4.0.dist-info/METADATA").write_text(
        "Metadata-Version: 2.1\nName: robosuite\nVersion: 1.4.0\n")
    prefix = root / "sim-env"
    (prefix / "bin").mkdir(parents=True)
    python = prefix / "bin/python"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{site}${{PYTHONPATH:+:$PYTHONPATH}}" exec "{real}" "$@"\n')
    python.chmod(0o755)
    return prefix


def scripted_codex(root: Path, decisions: list[dict]) -> tuple[Path, Path]:
    """Providers file declaring the `codex_exec` provider with the scripted program, and its home."""
    home = root / "codex-home"
    home.mkdir()
    (home / "decisions.json").write_text(json.dumps(decisions))
    program = root / "codex"
    shutil.copy2(FAKES / "codex", program)
    providers = root / "providers.json"
    providers.write_text(json.dumps({"providers": {"codex": {
        "api_mode": "codex_exec", "env": "OEH_CODEX_HOME", "program": str(program), "reasoning_effort": "high"}}}))
    return providers, home


class LiberoWorld:
    def __init__(self, root: Path, benchmark: str):
        self.root, self.benchmark = root, benchmark
        self.case = copy.deepcopy(CASES[benchmark])
        self.openwam = root / "OpenWAM"
        shutil.copytree(PINNED, self.openwam)
        deploy = self.openwam / "openwam/deploy"
        deploy.mkdir(parents=True)
        (self.openwam / "openwam/__init__.py").write_text("")
        (deploy / "__init__.py").write_text("")
        shutil.copy2(FAKES / "openwam_server.py", deploy / "server.py")
        for name in ("obs_preprocess.py", "policy.py"):
            (deploy / name).write_text(f"# fixture placeholder for the pinned {name}\n")
        self.openwam_commit = git_commit(self.openwam)

        self.bench = root / ("LIBERO" if benchmark == "libero" else "LIBERO-plus")
        shutil.copytree(FAKES / "libero", self.bench / "libero")
        if benchmark == "libero_plus":
            shutil.copytree(FAKES / "torch", self.bench / "torch")
        names = SPATIAL if benchmark == "libero" else PLUS_SPATIAL
        suite_names = {"libero_spatial": names, "libero_object": ["pick_up_the_alphabet_soup_and_place_it_in_the_basket"],
                       "libero_goal": ["open_the_middle_drawer_of_the_cabinet"],
                       "libero_10": ["LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket"]}
        (self.bench / "libero/libero/benchmark/libero_suite_task_map.py").write_text(
            "libero_task_map = " + json.dumps(suite_names, indent=4) + "\n")
        for suite, tasks in suite_names.items():
            for task in tasks:
                bddl = self.bench / "libero/libero/bddl_files" / suite / f"{task}.bddl"
                bddl.parent.mkdir(parents=True, exist_ok=True)
                bddl.write_text(f"(define (problem {task}))\n")
                init = self.bench / "libero/libero/init_files" / suite / f"{task}.pruned_init"
                init.parent.mkdir(parents=True, exist_ok=True)
                init.write_text(json.dumps([[float(i), float(i) / 2, 0.0] for i in range(50)]))
                # The fake loader reads <task>.pruned_init; LIBERO-Plus's resolves a perturbed name to its base file.
                resolved = plus_init_states_file(suite, task) if benchmark == "libero_plus" else None
                if resolved:
                    target = self.bench / "libero/libero/init_files" / resolved
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(init.read_text())
        (self.bench / "libero/libero/assets").mkdir(parents=True)
        (self.bench / "libero/libero/assets/README").write_text("fixture assets\n")
        if benchmark == "libero_plus":
            rows = [{"id": i + 1, "name": name, "category": "Background Textures", "difficulty_level": 1 + i % 3}
                    for i, name in enumerate(PLUS_SPATIAL)]
            rows[4]["difficulty_level"] = 1
            (self.bench / "libero/libero/benchmark/task_classification.json").write_text(
                json.dumps({"libero_spatial": rows}))
        self.source_commit = git_commit(self.bench)

        self.checkpoint = root / "OpenWAM-Alpha-Sim-LIBERO"
        self.checkpoint.mkdir()
        (self.checkpoint / "checkpoint_step_10690.safetensors").write_bytes(b"fixture weights")
        (self.checkpoint / "config.yaml").write_text("dataloader: {name: libero}\n")
        (self.checkpoint / "normalization_stats.npy").write_bytes(b"fixture normalizer")
        weight = sha_file(self.checkpoint / "checkpoint_step_10690.safetensors")
        self.weight_set = hashlib.sha256(weight.encode()).hexdigest()
        self.normalizer = sha_file(self.checkpoint / "normalization_stats.npy")
        self.panel = self.write_panel()
        self.sim_prefix = make_sim_env(root)

    def write_panel(self, case: dict | None = None) -> Path:
        benchmarks = {name: {"status": "frozen", "cases": [{"case_id": f"{name}__fixture", "role": "pilot"}]}
                      for name in ("robodojo", "libero", "libero_plus", "robotwin")}
        benchmarks[self.benchmark]["cases"] = [case or self.case]
        path = self.root / "task-panel.json"
        path.write_text(json.dumps({"schema": "oeh.eval.task_panel.v1", "benchmarks": benchmarks}))
        return path

    def settings(self) -> dict:
        seed, rng = SEED[self.benchmark]
        settings = {"suite": self.case["suite"], "task_id": self.case["task_id"],
                    "task_name": self.case["task_name"], "init_state_index": self.case["init_state_index"],
                    "source_commit": self.source_commit, "openwam_commit": self.openwam_commit,
                    "protocol": {**PROTOCOL, "seed": seed, "rng_mode": rng},
                    "openwam_server": {"deploy_config": str(self.openwam / "configs/deploy.yaml"),
                                       "device": "cuda:0", "flags": dict(FLAGS)}}
        if self.benchmark == "libero_plus":
            settings.update(category=self.case["category"], difficulty_level=self.case["difficulty_level"],
                            base_task=self.case["base_task"])
        return settings

    def condition(self, kind: str, policy_config: Path | None = None, codex_home: Path | None = None,
                  **model) -> dict:
        return {"display_name": kind, "policy": {
                    "kind": "oeh" if policy_config else "openwam_direct", "dir": str(self.openwam),
                    "env": str(env_prefix()), "eval_env": str(self.sim_prefix),
                    "checkpoint_dir": str(self.checkpoint), "checkpoint_name": "checkpoint_step_10690.safetensors",
                    "endpoint": "ws://127.0.0.1:<free port> (oeh_policy.libero_server)" if policy_config else None},
                "model": {"model_id": "OpenWAM-Alpha-Sim-LIBERO", "checkpoint_sha256": self.weight_set,
                          "normalization_sha256": self.normalizer, **model},
                "inputs": {"permitted_observations": ["images", "prompt", "state"],
                           "action_limits": {"source": "official OpenWAM EEF10 -> OSC7", "native": "libero_osc7",
                                             "low": -1.0, "high": 1.0, "parity_atol": 1e-05}},
                "budgets": {"max_chunk_steps": 1, "native_step_limit": 600, "wall_seconds": 120,
                            "server_ready_seconds": 60},
                "compute": {"policy_gpu_model": "fixture", "env_gpu_model": "fixture", "driver_version": "fixture",
                            "simulator_version": "fixture", "policy_env_identity": "fixture",
                            "sim_env_identity": "fixture", "concurrency": 1, "policy_gpu": 0, "env_gpu": 0},
                "configuration": {"policy_config": str(policy_config),
                                  **({"codex_home": str(codex_home)} if codex_home else {})}
                if policy_config else {},
                "evidence_requirements": OEH_EVIDENCE if policy_config else DIRECT_EVIDENCE}

    def campaign(self, conditions: dict, *, comparisons: list | None = None, settings: dict | None = None,
                 name: str = "campaign.json") -> Path:
        config = {"schema": "oeh.eval.campaign.v3", "adapter": self.benchmark, "split": "development",
                  "seeds": [SEED[self.benchmark][0]], "benchmark_root": str(self.bench),
                  "openwam_root": str(self.openwam), "benchmark_settings": settings or self.settings(),
                  "task_panel": {"path": str(self.panel), "sha256": sha_file(self.panel),
                                 "case_id": self.case["case_id"]},
                  "assets": {}, "conditions": conditions, "comparisons": comparisons or []}
        path = self.root / name
        path.write_text(json.dumps(config, indent=2))
        return path

    def freeze_oeh(self, name: str, kernel: Path, *, mode: str = "fast", providers: Path | None = None,
                   escalation: dict | None = None, **changes) -> Path:
        """Freeze the repository's own LIBERO fast or hybrid template against this world."""
        from oeh_policy.libero_config import freeze
        from oeh_policy.contracts import encoded
        folder = "libero" if self.benchmark == "libero" else "libero-plus"
        template = json.loads((POLICY_EXAMPLES / f"{folder}-{mode}.template.json").read_text())
        template.update(source_root=str(self.openwam), benchmark_root=str(self.bench),
                        checkpoint_dir=str(self.checkpoint), official_deploy_config=str(self.openwam / "configs/deploy.yaml"),
                        official_client_config=str(self.openwam / "benchmarks" / folder / "policy_config.yml"),
                        kernel=str(kernel), output=str(self.root / f"oeh-runtime-{name}"),
                        compute={"device": "cuda:0", "gpu": "fixture", "server_env": "fixture"},
                        wall_seconds=120, decision_seconds=30)
        if mode == "hybrid":
            template["brain"]["providers_path"] = str(providers)
            template["osc_controller"] = {"python": str(self.sim_prefix / "bin/python")}
            template["escalation"].update(escalation or {})
        template["native"].update(suite=self.case["suite"], task_id=self.case["task_id"])
        for key, value in changes.items():
            template[key] = value
        path = self.root / f"{name}.frozen.json"
        path.write_bytes(encoded(freeze(template)))
        return path
