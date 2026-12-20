"""The rdmem-v1 matrix: direct only, the Memory panel, layout selection, against a fixture pod."""

import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from oeh_eval.contracts import AttemptPlan
from oeh_eval.matrix import compile_matrix, format_status, load_spec, matrix_status, run_matrix, verify_lock
from oeh_eval.matrix_emit import CompileError
from oeh_eval.registry import applied, launch_environment, load_config
from oeh_eval.record import sha_file
from oeh_eval.robodojo import ADDITIONAL_INFO_LINE, LAYOUT_SELECTION_METHOD, LAYOUT_SELECTION_SOURCES
from oeh_eval.tables import build_tables

import robodojo_official_fake as official
from robodojo_client_fixture import EVAL_ENV
from test_matrix import PINS, build_pod, fit_robodojo_client, write

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
RDMEM = PACKAGE / "examples/matrix/rdmem-v1.yaml"
MEMORY_PANEL = PACKAGE / "examples/robodojo-memory-panel-v1.json"
PANEL_IN_POD = "python/oeh-eval/examples/robodojo-memory-panel-v1.json"
DIRECT = "openwam_direct"


def build_rdmem_pod(tmp: Path) -> dict:
    """build_pod's layout plus the Memory tasks, their seed-0 layout directories and the official files layout
    selection depends on, committed in the fixture RoboDojo checkout; the rdmem spec with the fixture pins."""
    pod = build_pod(tmp)
    robo = pod["robo"]
    panel = json.loads(MEMORY_PANEL.read_text())
    entry = panel["benchmarks"]["robodojo"]
    write(robo / "env_cfg/arx_x5.yml", "config_name: arx_x5\ncollect_freq: 25\n")
    write(robo / "src/eval_client/eval_env.py", EVAL_ENV)
    write(robo / "env/seed_manager/seed_manager.py", "# fixture official seed manager\n")
    write(robo / "scripts/internal/run_policy_eval.sh", f"#!/bin/bash\n{ADDITIONAL_INFO_LINE}\n")
    write(robo / "scripts/robodojo.sh", official.script()).chmod(0o755)
    for task, layouts in entry["layout_sets"].items():
        write(robo / f"task/RoboDojo/config/{task}.yml", f"task: {task}\n")
        write(robo / f"task/RoboDojo/tasks/{task}.py",
              f"class Task:\n    def __init__(self):\n        self.step_lim = {entry['step_limits'][task]}\n")
        for item in layouts["files"]:
            item["sha256"] = sha_file(write(robo / layouts["directory"] / item["file"],
                                            json.dumps({"fixture_layout": item["file"]})))
    for case in entry["cases"]:
        case["layout"]["sha256"] = sha_file(robo / case["layout"]["path"])
    subprocess.run(["git", "-C", str(robo), "add", "env_cfg", "src", "env", "scripts", "task", "Assets"], check=True)
    subprocess.run(["git", "-C", str(robo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit",
                    "-qm", "memory fixture"], check=True)
    head = subprocess.check_output(["git", "-C", str(robo), "rev-parse", "HEAD"], text=True).strip()
    pod["heads"]["robodojo"] = head
    pod["identity"]["robodojo"]["head"] = head
    write(pod["state"] / "oeh-identity.json", json.dumps(pod["identity"], indent=2, sort_keys=True))
    write(pod["oeh"] / PANEL_IN_POD, json.dumps(panel, indent=2))
    spec = RDMEM.read_text().replace("/workspace/oeh-rdmem/python", str(pod["oeh"] / "python"))
    for key, pin in pod["heads"].items():
        spec = spec.replace(PINS[key], pin)
    pod["spec"] = write(tmp / "rdmem-v1.yaml", fit_robodojo_client(spec))
    pod["panel"] = panel
    return pod


class RdmemMatrixTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_rdmem_pod(self.tmp)
        self.out = self.tmp / "rdmem"
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": "400"})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def compile(self, **kwargs):
        kwargs.setdefault("roles", ["pilot"])
        return compile_matrix(self.pod["spec"], self.out, roots=self.pod["roots"], **kwargs)

    def test_memory_panel_without_task_field_compiles_review_for_all_six_tasks(self):
        import shutil
        import yaml
        from oeh_eval.matrix_emit import model_call_seconds

        template = "python/oeh-policy/examples/openwam-review.template.json"
        repo = PACKAGE.parents[1]
        shutil.copy(repo / template, write(self.pod["oeh"] / template, ""))
        spec = yaml.safe_load((PACKAGE / "examples/matrix/rdmem-review-v1.yaml").read_text())
        for name, head in self.pod["heads"].items():
            if name in spec["benchmarks"]["robodojo"]["pins"]:
                spec["benchmarks"]["robodojo"]["pins"][name] = head
        spec_path = write(self.tmp / "rdmem-review.yaml", yaml.safe_dump(spec))
        lock = compile_matrix(spec_path, self.out, roots=self.pod["roots"],
                              state=self.pod["state"], roles=["pilot"])
        self.assertEqual(len(lock["cases"]), 6)
        self.assertEqual(lock["warnings"], [])
        pilots = {c["case_id"]: c for c in self.pod["panel"]["benchmarks"]["robodojo"]["cases"]
                  if c["role"] == "pilot"}
        for case in lock["cases"]:
            panel_case = pilots[case["case_id"]]
            self.assertNotIn("task", panel_case)
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text())
            self.assertEqual(frozen["review"]["task"], panel_case["runtime_task"])
            self.assertEqual(frozen["native_step_limit"], panel_case["native_step_limit"])
            self.assertLessEqual(model_call_seconds(frozen), 120)
            self.assertEqual(frozen["review"]["teacher"]["api"], "codex_app_server")

    def test_example_spec_is_direct_only_robodojo_with_layout_selection(self):
        spec = load_spec(RDMEM)
        self.assertEqual(spec["campaign_id"], "rdmem-v1")
        self.assertEqual([item["role"] for item in spec["conditions"]], ["direct"])
        self.assertEqual(spec["comparisons"], [])
        self.assertEqual(spec["panel"], "/workspace/oeh-rdmem/" + PANEL_IN_POD)
        self.assertEqual({name: block.get("enabled", True) for name, block in spec["benchmarks"].items()},
                         {"robodojo": True, "libero": False, "libero_plus": False, "robotwin": False})
        robodojo = spec["benchmarks"]["robodojo"]
        self.assertEqual(robodojo["layout_selection"], LAYOUT_SELECTION_METHOD)
        self.assertEqual(robodojo["launch_environment"]["PYTHONPATH"].split(":"),
                         [f"/workspace/oeh-rdmem/python/{name}" for name in ("oeh-eval", "oeh-policy", "oeh-sdk")])
        self.assertEqual(robodojo["checkpoint"]["revision"], "2c1302294e3ba8319bbdb2c803b7a27de9292d03")

    def test_six_review_cases_compile_for_two_eval_nodes_and_one_remote_wam(self):
        import runpy
        import shutil
        import yaml
        from oeh_eval.serving import service_command, static_issues
        from oeh_eval.install import install_direct_adapter

        repo = PACKAGE.parents[1]
        install_direct_adapter(self.pod["xpl"], shared=True)
        template = "python/oeh-policy/examples/openwam-review.template.json"
        shutil.copy(repo / template, write(self.pod["oeh"] / template, ""))
        spec = yaml.safe_load((PACKAGE / "examples/matrix/rdmem-review-pool-v2.yaml").read_text())
        for name, head in self.pod["heads"].items():
            if name in spec["benchmarks"]["robodojo"]["pins"]:
                spec["benchmarks"]["robodojo"]["pins"][name] = head
        spec_path = write(self.tmp / "rdmem-review-pool.yaml", yaml.safe_dump(spec))
        lock = compile_matrix(spec_path, self.out, roots=self.pod["roots"], state=self.pod["state"])
        self.assertEqual(lock["warnings"], [])
        self.assertEqual(len(lock["cases"]), 6)
        launcher = runpy.run_path(str(repo / "experiments/stmem-memory-review/pool.py"))
        launcher["check_lock"](self.out)
        commands = [launcher["commands"]("eval", self.out, node) for node in (1, 2)]
        self.assertEqual([len(group) for group in commands], [3, 3])
        selected = [cmd[cmd.index("--case") + 1] for group in commands for cmd in group]
        self.assertEqual(len(set(selected)), 6)
        self.assertEqual(set(selected), {case["case_id"] for case in lock["cases"]})
        for case in lock["cases"]:
            config = json.loads(Path(case["config"]).read_text())
            compute = config["conditions"]["openwam_oeh_review"]["compute"]
            self.assertEqual(static_issues(compute, "xpolicylab"), [])
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text())
            self.assertEqual(frozen["review"]["task"], case["task"])
            self.assertEqual(frozen["review"]["teacher"]["api"], "codex_app_server")
        serve = launcher["commands"]("serve", self.out)[0]
        config_path = Path(serve[serve.index("--config") + 1])
        self.assertTrue(config_path.is_file())
        command = service_command(config_path, hostname="inference-pod", advertise="infer.private")
        argv = command["argv"]
        self.assertEqual(argv[argv.index("--max-sessions") + 1], "16")
        self.assertEqual(argv[argv.index("--advertise") + 1], "infer.private")
        self.assertEqual(len(command["session_ports"]), 16)
        self.assertIn("stmem-memory-review-v2", command["manifest"])

    def test_k4_and_task_tree_freeze_same_case_and_cost_settings(self):
        import yaml
        from oeh_eval.install import install_direct_adapter
        install_direct_adapter(self.pod['xpl'], shared=True)
        repo = PACKAGE.parents[1]
        frozen = []
        for profile, enabled in [('k4', False), ('task-tree-k4', True)]:
            template = 'openwam-review-stmem-press-k4.template.json'
            review = json.loads((repo / 'python/oeh-policy/examples' / template).read_text())
            if enabled:
                review['semmem'] = {'policy': 'task-tree', 'max_depth': 5}
            review['stmem'].update(
                da3_checkpoint=str(write(self.tmp/'da3/model.safetensors','fixture').parent),
                sam3_checkpoint=str(write(self.tmp/'sam3.pt','fixture')),
                calibration_file=str(write(self.tmp/'camera.json','{}')))
            write(self.pod['oeh']/'python/oeh-policy/examples'/template,json.dumps(review))
            spec = yaml.safe_load((PACKAGE/'examples/matrix/rdmem-review-stmem-press-k4-v1.yaml').read_text())
            for pin,head in self.pod['heads'].items():
                if pin in spec['benchmarks']['robodojo']['pins']:
                    spec['benchmarks']['robodojo']['pins'][pin]=head
            # Use the fixture's full panel and select its press pilot: identical frozen inputs for both arms.
            spec['panel']=str(self.pod['oeh']/PANEL_IN_POD)
            spec['roles']=['pilot']
            panel=json.loads(json.dumps(self.pod['panel']))
            entry=panel['benchmarks']['robodojo']
            entry['cases']=[c for c in entry['cases'] if c['runtime_task']=='press_by_number']
            entry['tasks']=['press_by_number']
            for key in ['layout_sets','step_limits','pilot_layouts']:
                entry[key]={'press_by_number':entry[key]['press_by_number']}
            panel_path=write(self.tmp/f'panel-{profile}.json',json.dumps(panel))
            spec['panel']=str(panel_path)
            path=write(self.tmp/f'{profile}.yaml',yaml.safe_dump(spec))
            lock=compile_matrix(path,self.tmp/profile,roots=self.pod['roots'],state=self.pod['state'],roles=['pilot'])
            self.assertEqual(len(lock['cases']),1)
            self.assertEqual(lock['warnings'],[])
            case=lock['cases'][0]
            policy=json.loads(Path(case['policy_configs']['oeh_review']['path']).read_text())
            self.assertEqual(policy['review']['task'],'press_by_number')
            self.assertEqual(policy['review']['teacher']['image_downsample_k'],4)
            self.assertEqual(policy['review']['teacher']['max_input_chars'],750000)
            self.assertEqual(policy['stmem']['task_protocol'],'press_by_number-public-v1')
            conditions = json.loads(Path(case['config']).read_text())['conditions']
            self.assertEqual(len(conditions), 1)
            self.assertIn('simulation_clock', next(iter(conditions.values()))['inputs']['permitted_observations'])
            model = next(iter(conditions.values()))['model']
            if enabled:
                self.assertEqual(model['semantic_memory'], 'hierarchical-policy')
                self.assertIn('SemMem hierarchical-policy', model['model_id'])
                self.assertIn('task_tree_queries', model['teacher_inputs'])
                self.assertNotIn('press_event_queries', model['teacher_inputs'])
            frozen.append((case['case_id'],policy))
        self.assertEqual(frozen[0][0],frozen[1][0])
        self.assertEqual(frozen[0][1]['review'],frozen[1][1]['review'])
        self.assertNotIn('semmem',frozen[0][1])
        self.assertEqual(frozen[1][1]['semmem'], {'policy':'hierarchical-policy','max_depth':5})

    def test_six_review_stmem_cases_compile_for_two_hosts_that_each_serve_their_own_wam(self):
        """Host-local 2-GPU layout: simulators on GPU0, this host's shared OpenWAM on GPU1, no pool or relay."""
        from oeh_eval.install import install_direct_adapter
        install_direct_adapter(self.pod["xpl"], shared=True)
        for name, gpu in (("stmem-local2x-v1", "NVIDIA L40S"), ("stmem-local2x-a40-v1", "NVIDIA A40")):
            with self.subTest(name):
                self.check_local2x(name, gpu)

    def check_local2x(self, name, gpu):
        import shutil
        import yaml
        from oeh_eval.serving import is_remote, manifest_path, service_command, static_issues

        repo = PACKAGE.parents[1]
        template = "python/oeh-policy/examples/openwam-review-stmem.template.json"
        review = json.loads((repo / template).read_text())
        review["stmem"].update(  # the freeze hashes these files: fixture stand-ins for the volume's weights
            da3_checkpoint=str(write(self.tmp / "da3/model.safetensors", "da3").parent),
            sam3_checkpoint=str(write(self.tmp / "sam3.pt", "sam3")),
            calibration_file=str(write(self.tmp / "robodojo-cameras.json", "{}")))
        write(self.pod["oeh"] / template, json.dumps(review))
        spec = yaml.safe_load((PACKAGE / f"examples/matrix/rdmem-review-{name}.yaml").read_text())
        for pin, head in self.pod["heads"].items():
            if pin in spec["benchmarks"]["robodojo"]["pins"]:
                spec["benchmarks"]["robodojo"]["pins"][pin] = head
        spec_path = write(self.tmp / f"{name}.yaml", yaml.safe_dump(spec))
        out = self.tmp / name
        from test_matrix import host_record
        host = host_record(self.pod["state"], f"{name}-host", f"{gpu}, 595.91.07\n{gpu}, 595.91.07\n")
        lock = compile_matrix(spec_path, out, roots=self.pod["roots"], state=self.pod["state"], host_state=host)
        self.assertEqual(lock["warnings"], [])
        self.assertEqual({case["case_id"] for case in lock["cases"]},
                         {line for line in (repo / "experiments/review-stmem/cases.txt").read_text().split()})
        for case in lock["cases"]:
            config = json.loads(Path(case["config"]).read_text())
            self.assertEqual(set(config["conditions"]), {"openwam_oeh_review_stmem"})
            compute = config["conditions"]["openwam_oeh_review_stmem"]["compute"]
            self.assertEqual(static_issues(compute, "xpolicylab"), [])
            self.assertFalse(is_remote(compute))
            self.assertEqual((compute["concurrency"], compute["env_gpu"], compute["policy_gpu"]), (3, 0, 1))
            self.assertEqual((compute["env_gpu_model"], compute["policy_gpu_model"]), (gpu, gpu))
            frozen = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text())
            self.assertEqual(frozen["review"]["teacher"]["api"], "codex_app_server")
            self.assertIn("stmem", frozen)
        command = service_command(Path(lock["cases"][0]["config"]), hostname="eval-host")
        argv = command["argv"]
        self.assertEqual(argv[argv.index("--max-sessions") + 1], "3")
        self.assertEqual(argv[argv.index("--gpu") + 1], "1")
        self.assertNotIn("--advertise", argv)
        self.assertEqual(command["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(Path(command["manifest"]), manifest_path(compute["serving"], 1, "eval-host"))
        self.assertTrue(command["manifest"].endswith(f"serving/{name}/eval-host/gpu1.json"))

    def test_pilot_cases_compile_into_direct_only_configs_that_select_their_layout(self):
        lock = self.compile()
        pilots = {case["case_id"] for case in self.pod["panel"]["benchmarks"]["robodojo"]["cases"]
                  if case["role"] == "pilot"}
        self.assertEqual({case["case_id"] for case in lock["cases"]}, pilots)
        self.assertEqual(lock["warnings"], [])
        self.assertEqual(lock["conditions"], [{"id": DIRECT, "role": "direct",
                                               "display_name": "OpenWAM direct (official loop)"}])
        layout_sets = self.pod["panel"]["benchmarks"]["robodojo"]["layout_sets"]
        for case in lock["cases"]:
            self.assertEqual(case["condition_roles"], {DIRECT: "direct"})
            self.assertEqual(case["policy_configs"], {})
            data = json.loads(Path(case["config"]).read_text())
            self.assertEqual(list(data["conditions"]), [DIRECT])
            self.assertEqual(data["comparisons"], [])
            self.assertEqual(data["layout_selection"], {"method": LAYOUT_SELECTION_METHOD,
                                                        "layout_count": layout_sets[case["task"]]["count"]})
            self.assertEqual(set(data["launch_environment"]), {"PYTHONPATH", "OEH_CODEX_HOME"})
            with applied(launch_environment(Path(case["config"]))):
                config = load_config(Path(case["config"]))
                config.freeze()
                plan = AttemptPlan("preflight-only", config.split, config.scenario(0, DIRECT),
                                   config.conditions[DIRECT], self.tmp / "never-run")
                self.assertEqual(config.make_scenario().preflight(plan), [], case["case_id"])
        robo = self.pod["robo"]
        for relative in LAYOUT_SELECTION_SOURCES:
            self.assertIn(str(robo / relative), lock["sources"])
        self.assertIn(str(robo / "Assets/Eval_Layout/RoboDojo/arx_x5/0/swap_T_54.json"), lock["sources"])
        self.assertFalse([path for path in lock["sources"] if "OEHEvalOEHInternalPolicy" in path
                          or "/OEHInternalPolicy/" in path])  # a direct-only lock depends on no OEH adapter
        verify_lock(self.out / "matrix.lock.json")

    def test_a_pilot_case_runs_its_layout_and_the_tables_show_only_the_direct_condition(self):
        self.compile()
        case_id = "swap_T__standard__g0__l13"
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", cases=[case_id], runner_id="rdmem-test"), 0)
        attempts = self.out / "robodojo" / case_id / "attempts"
        seal = json.loads((attempts / f"oeheval-swap_T-0-{DIRECT}" / "seal.json").read_text())
        self.assertEqual(seal["status"], "completed", seal.get("status_reason"))
        self.assertEqual(seal["native_outcome"]["actual_layout"], "13")
        self.assertIn("resume_manifest", seal["attachments"])
        status = matrix_status(self.out / "matrix.lock.json")
        row = next(item for item in status["rows"] if item["case_id"] == case_id)
        self.assertEqual(row["roles"], {"direct": "completed"})
        self.assertIn("not planned", format_status(status))
        tables = build_tables([self.out / "robodojo"], lock=self.out / "matrix.lock.json")
        cases = tables["benchmarks"]["robodojo"]["cases"]
        done = next(item for item in cases if item["case_id"] == case_id)
        self.assertEqual(done["cells"]["direct"]["status"], "completed")
        self.assertEqual({done["cells"][role]["status"] for role in ("oeh_fast", "oeh_hybrid")}, {"not_planned"})
        self.assertEqual({item["domain"] for item in tables["benchmarks"]["robodojo"]["domains"]},
                         {case["domain"] for case in self.pod["panel"]["benchmarks"]["robodojo"]["cases"]
                          if case["role"] == "pilot"})

    def test_spec_declares_each_role_at_most_once_and_compares_only_declared_roles(self):
        text = self.pod["spec"].read_text()
        # The OEH arm's own lock on the same cases declares only its OEH role.
        hybrid_only = write(self.tmp / "hybrid-only.yaml", text.replace(
            "  - {id: openwam_direct, role: direct, display_name: OpenWAM direct (official loop)}",
            "  - {id: openwam_oeh_hybrid, role: oeh_hybrid, display_name: hybrid}"))
        self.assertEqual([item["role"] for item in load_spec(hybrid_only, self.pod["roots"])["conditions"]],
                         ["oeh_hybrid"])
        twice = write(self.tmp / "twice.yaml", text.replace(
            "  - {id: openwam_direct, role: direct, display_name: OpenWAM direct (official loop)}",
            "  - {id: openwam_direct, role: direct, display_name: a}\n  - {id: second_direct, role: direct, "
            "display_name: b}"))
        with self.assertRaisesRegex(CompileError, "each at most once"):
            load_spec(twice, self.pod["roots"])
        compared = write(self.tmp / "compared.yaml", text.replace(
            "comparisons: []", "comparisons:\n  - {id: p, left: direct, right: oeh_fast, match_on: [seed], "
                               "require_equal: []}"))
        with self.assertRaisesRegex(CompileError, "declared condition roles"):
            load_spec(compared, self.pod["roots"])

    def test_tables_pair_a_case_across_the_direct_lock_and_a_later_oeh_lock(self):
        """The OEH arm is its own lock on the same panel cases: one row per case, the hybrid cell from its lock,
        the 1-3 pair by the report's pair logic on (case, seed, layout, initial state), unpaired cases listed."""
        self.compile(roles=["pilot"])
        hybrid_spec = write(self.tmp / "hybrid.yaml", self.pod["spec"].read_text().replace(
            "  - {id: openwam_direct, role: direct, display_name: OpenWAM direct (official loop)}",
            "  - {id: openwam_oeh_hybrid, role: oeh_hybrid, display_name: OpenWAM through OEH hybrid}"))
        hybrid_out = self.tmp / "rdmem-hybrid"
        compile_matrix(hybrid_spec, hybrid_out, roots=self.pod["roots"], roles=["pilot"])
        locks = [self.out / "matrix.lock.json", hybrid_out / "matrix.lock.json"]
        matched, unmatched, unrun = ("swap_T__standard__g0__l13", "cover_blocks__standard__g0__l0",
                                     "swap_blocks__standard__g0__l49")
        steps = {matched: "400", unmatched: "800"}
        for lock in locks:
            for case in (matched, unmatched):
                variant = {"FAKE_STATE_VARIANT": "other"} if lock == locks[1] and case == unmatched else {}
                with patch.dict(os.environ, {"FAKE_STEP_LIM": steps[case], **variant}):
                    self.assertEqual(run_matrix(lock, cases=[case], runner_id="rdmem-test"), 0)
        run_matrix(locks[0], cases=[unrun], runner_id="rdmem-test")  # direct only; its hybrid never runs
        tables = build_tables([self.out / "robodojo", hybrid_out / "robodojo"], lock=locks)
        rows = {row["case_id"]: row for row in tables["benchmarks"]["robodojo"]["cases"]}
        self.assertEqual(len(rows), 6)  # one row per panel case, not one per lock
        row = rows[matched]
        self.assertEqual((row["cells"]["direct"]["status"], row["cells"]["oeh_hybrid"]["status"]),
                         ("completed", "completed"))
        self.assertEqual(row["cells"]["oeh_fast"]["status"], "not_planned")
        self.assertEqual(row["parity_1_3"]["status"], "matched")
        self.assertTrue(row["parity_1_3"]["cross_lock"])
        self.assertEqual(len(row["campaigns"]), 2)
        self.assertEqual(rows[unmatched]["parity_1_3"]["status"], "initial_state_mismatch")
        self.assertEqual(rows[unrun]["cells"]["oeh_hybrid"]["status"], "missing")
        listed = {(item["case_id"], item["status"]) for item in tables["benchmarks"]["robodojo"]["unpaired"]}
        self.assertIn((unmatched, "initial_state_mismatch"), listed)
        self.assertIn((unrun, "missing_condition"), listed)
        self.assertNotIn(matched, {case for case, _ in listed})
        delta = next(item for item in tables["benchmarks"]["robodojo"]["deltas"]
                     if item["id"] == "oeh_hybrid-direct" and item["basis"] == "judged")
        # The initial-state mismatch leaves the delta (review 2026-09-28, e13); it is listed, not dropped silently.
        self.assertEqual(delta["pairs"], 1)
        self.assertIn((unmatched, "pair initial_state_mismatch"),
                      {(item["case_id"], item["reason"]) for item in delta["excluded"]})
        from oeh_eval.tables import render_markdown
        text = render_markdown(tables)
        self.assertIn("Pairs that do not match", text)
        self.assertIn("Parity 1↔3", text)
        with self.assertRaisesRegex(ValueError, "same compute identity"):
            build_tables([self.out / "robodojo"], lock=[locks[0], locks[0]])

    def test_a_lock_for_another_driver_is_an_alternative_and_a_case_seals_under_one_identity(self):
        """Two locks of the same plan for two compute identities (drivers): each case runs under one of them; the
        tables show one row per case with the identity it ran under, a by-compute breakdown, and refuse a case
        sealed under both identities."""
        from test_matrix import host_record
        self.compile(roles=["pilot"])
        other = host_record(self.pod["state"], "pod-b", "NVIDIA L40S, 580.126.20, 46068 MiB\n")
        out_b = self.tmp / "rdmem-b"
        compile_matrix(self.pod["spec"], out_b, roots=self.pod["roots"], roles=["pilot"], host_state=other)
        locks = [self.out / "matrix.lock.json", out_b / "matrix.lock.json"]
        first, second = "swap_T__standard__g0__l13", "cover_blocks__standard__g0__l0"
        with patch.dict(os.environ, {"FAKE_STEP_LIM": "400"}):
            self.assertEqual(run_matrix(locks[0], cases=[first], runner_id="rdmem-a"), 0)
        with patch.dict(os.environ, {"FAKE_STEP_LIM": "800"}), \
                patch("oeh_eval.matrix.socket.gethostname", return_value="pod-b"):
            self.assertEqual(run_matrix(locks[1], cases=[second], runner_id="rdmem-b"), 0)
        tables = build_tables([self.out / "robodojo", out_b / "robodojo"], lock=locks)
        table = tables["benchmarks"]["robodojo"]
        rows = {row["case_id"]: row for row in table["cases"]}
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[first]["cells"]["direct"]["compute"], "NVIDIA L40S / driver 580.159.04")
        self.assertEqual(rows[second]["cells"]["direct"]["compute"], "NVIDIA L40S / driver 580.126.20")
        by_compute = {item["compute"]: item["direct"]["judged"] for item in table["computes"]}
        self.assertEqual(by_compute, {"NVIDIA L40S / driver 580.159.04": 1, "NVIDIA L40S / driver 580.126.20": 1,
                                      "(not run)": 0})
        from oeh_eval.tables import render_markdown
        self.assertIn("By compute identity", render_markdown(tables))
        with patch.dict(os.environ, {"FAKE_STEP_LIM": "400"}), \
                patch("oeh_eval.matrix.socket.gethostname", return_value="pod-b"):
            self.assertEqual(run_matrix(locks[1], cases=[first], runner_id="rdmem-b"), 0)  # the same case again
        with self.assertRaisesRegex(ValueError, "sealed once, under one compute identity"):
            build_tables([self.out / "robodojo", out_b / "robodojo"], lock=locks)
        with self.assertRaisesRegex(ValueError, "same compute identity"):
            build_tables([self.out / "robodojo"], lock=[locks[0], locks[0]])

    def test_an_attempt_interrupted_under_one_identity_and_set_aside_yields_to_the_other_identity(self):
        """Every pod terminated at $0: an attempt of lock A is left unsealed. rdmem_set_aside.py moves it under
        <case>/interrupted/ and the case runs under lock B; the tables take B's seal and note the interruption."""
        import shutil
        import subprocess
        import sys
        from test_matrix import host_record
        self.compile(roles=["pilot"])
        other = host_record(self.pod["state"], "pod-b", "NVIDIA L40S, 580.126.20, 46068 MiB\n")
        out_b = self.tmp / "rdmem-b"
        compile_matrix(self.pod["spec"], out_b, roots=self.pod["roots"], roles=["pilot"], host_state=other)
        locks = [self.out / "matrix.lock.json", out_b / "matrix.lock.json"]
        case_id = "swap_T__standard__g0__l13"
        with patch.dict(os.environ, {"FAKE_STEP_LIM": "400"}):
            self.assertEqual(run_matrix(locks[0], cases=[case_id], runner_id="rdmem-a"), 0)
        # Make it look interrupted: an unsealed attempt and a dead runner's claim on lock A.
        attempt = next((self.out / "robodojo" / case_id / "attempts").iterdir())
        (attempt / "seal.json").unlink()
        (self.out / "robodojo" / case_id / ".claim").write_text(json.dumps(
            {"runner_id": "rdmem-a", "host": "dead-pod", "pid": 1, "started_at": "2026-09-26T18:20:00Z"}))
        with self.assertRaisesRegex(ValueError, "same condition role"):
            with patch.dict(os.environ, {"FAKE_STEP_LIM": "400"}), \
                    patch("oeh_eval.matrix.socket.gethostname", return_value="pod-b"):
                run_matrix(locks[1], cases=[case_id], runner_id="rdmem-b")
                build_tables([self.out / "robodojo", out_b / "robodojo"], lock=locks)
        shutil.rmtree(out_b / "robodojo" / case_id)
        script = HERE.parent / "ops/campaigns/rdmem-v1/scheduler/rdmem_set_aside.py"
        campaign = self.tmp / "campaign-links"
        (campaign / "rdmem-v1-real").mkdir(parents=True)
        (campaign / "rdmem-v1-real" / "matrix.lock.json").symlink_to(locks[0])
        (campaign / "rdmem-v1-real-b").mkdir(parents=True)
        (campaign / "rdmem-v1-real-b" / "matrix.lock.json").symlink_to(locks[1])
        logs = self.tmp / "logs"
        logs.mkdir()
        env = {**os.environ, "RDMEM_CAMPAIGN": str(campaign), "RDMEM_L": str(logs)}
        env.pop("SOLE_RUNNER", None)
        # A claim held on another host cannot be checked from here (matrix run --release-stale-claims took such
        # claims as dead): refused unless the operator says no other pod runs these locks ...
        refused = subprocess.run([sys.executable, str(script), "A", case_id], env=env, capture_output=True, text=True)
        self.assertIn("REFUSED", refused.stdout)
        self.assertIn("another host (dead-pod)", refused.stdout)
        self.assertTrue(any((self.out / "robodojo" / case_id / "attempts").iterdir()))
        # ... and even then while the attempt or the claim was written in the last 30 minutes.
        env["SOLE_RUNNER"] = "1"
        refused = subprocess.run([sys.executable, str(script), "A", case_id], env=env, capture_output=True, text=True)
        self.assertIn("min ago", refused.stdout)
        self.assertTrue((self.out / "robodojo" / case_id / ".claim").exists())
        old = time.time() - 7200
        for path in [attempt, *attempt.rglob("*"), self.out / "robodojo" / case_id / ".claim"]:
            os.utime(path, (old, old), follow_symlinks=False)
        result = subprocess.run([sys.executable, str(script), "A", case_id], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any((self.out / "robodojo" / case_id / "attempts").iterdir()))
        self.assertTrue(any((self.out / "robodojo" / case_id / "interrupted").iterdir()))
        self.assertFalse((self.out / "robodojo" / case_id / ".claim").exists())
        with patch.dict(os.environ, {"FAKE_STEP_LIM": "400"}), \
                patch("oeh_eval.matrix.socket.gethostname", return_value="pod-b"):
            self.assertEqual(run_matrix(locks[1], cases=[case_id], runner_id="rdmem-b"), 0)
        tables = build_tables([self.out / "robodojo", out_b / "robodojo"], lock=locks)
        row = next(item for item in tables["benchmarks"]["robodojo"]["cases"] if item["case_id"] == case_id)
        self.assertEqual(row["cells"]["direct"]["status"], "completed")
        self.assertEqual(row["cells"]["direct"]["compute"], "NVIDIA L40S / driver 580.126.20")
        self.assertEqual(len(row["interrupted_attempts"]), 1)
        from oeh_eval.tables import render_markdown
        self.assertIn("run under another compute identity", render_markdown(tables))
        refused = subprocess.run([sys.executable, str(script), "B", case_id], env=env, capture_output=True, text=True)
        self.assertIn("REFUSED", refused.stdout)  # B holds the seal now

    def test_locks_holding_the_same_panel_from_different_checkouts_are_one_plan(self):
        """The OEH arm runs from its own checkout, whose copy of the frozen panel has another path but the same
        content: one plan. A panel with other content is still refused."""
        self.compile(roles=["pilot"])
        copy = self.tmp / "other-checkout" / "robodojo-memory-panel-v1.json"
        copy.parent.mkdir()
        copy.write_bytes((self.pod["oeh"] / PANEL_IN_POD).read_bytes())
        spec = write(self.tmp / "hybrid-copy.yaml", self.pod["spec"].read_text().replace(
            "panel: ${oeh}/" + PANEL_IN_POD, f"panel: {copy}").replace(
            "  - {id: openwam_direct, role: direct, display_name: OpenWAM direct (official loop)}",
            "  - {id: openwam_oeh_hybrid, role: oeh_hybrid, display_name: hybrid}"))
        out = self.tmp / "hybrid-copy"
        compile_matrix(spec, out, roots=self.pod["roots"], roles=["pilot"])
        self.assertEqual(run_matrix(self.out / "matrix.lock.json", cases=["swap_T__standard__g0__l13"],
                                    runner_id="rdmem-test"), 0)
        tables = build_tables([self.out / "robodojo"], lock=[self.out / "matrix.lock.json", out / "matrix.lock.json"])
        self.assertEqual(len(tables["benchmarks"]["robodojo"]["cases"]), 6)
        changed = json.loads(copy.read_text())
        changed["panel_id"] = "something else"
        other = write(self.tmp / "other-panel.json", json.dumps(changed))
        spec2 = write(self.tmp / "hybrid-other.yaml", spec.read_text().replace(str(copy), str(other)))
        out2 = self.tmp / "hybrid-other"
        compile_matrix(spec2, out2, roots=self.pod["roots"], roles=["pilot"])
        with self.assertRaisesRegex(ValueError, "different task panels"):
            build_tables([self.out / "robodojo"], lock=[self.out / "matrix.lock.json", out2 / "matrix.lock.json"])

    def test_compile_refuses_a_panel_layout_the_official_order_puts_elsewhere(self):
        robo = self.pod["robo"]
        (robo / "Assets/Eval_Layout/RoboDojo/arx_x5/0/swap_T_3.json").unlink()  # ids after 2 shift by one
        with self.assertRaisesRegex(CompileError, "is not the panel's"):
            self.compile()

    def test_compile_refuses_a_nonzero_layout_without_layout_selection(self):
        # Without selection the official loop runs layout 0 and both arms would seal unjudged (review 2026-09-28).
        spec = write(self.tmp / "no-selection.yaml", self.pod["spec"].read_text().replace(
            "    layout_selection: robodojo_resume_manifest\n", ""))
        with self.assertRaisesRegex(CompileError, "swap_T__standard__g0__l13 is layout 13: RoboDojo runs layout 0 "
                                                  "unless the spec's robodojo block sets layout_selection"):
            compile_matrix(spec, self.tmp / "no-selection", roots=self.pod["roots"], roles=["pilot"])


if __name__ == "__main__":
    unittest.main()
