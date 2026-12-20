"""A RoboDojo condition on a model backend plugin (benchmarks.robodojo.backend, WallX): compile, freeze, Model load."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval import serving
from oeh_eval.matrix import compile_matrix
from oeh_policy.contracts import backend_checkpoint_identity

from test_default_spec import STEP_LIM, build_panel60_pod
from test_matrix import PINS, write

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60.yaml"
URL = "ws://127.0.0.1:21300"


class WallXSpecTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        for name in ("fast", "review"):
            template = f"python/oeh-policy/examples/openwam-{name}.template.json"
            shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        package = self.pod["oeh"] / "python/oeh-backend-wallx/oeh_backend_wallx"
        shutil.copytree(REPO / "python/oeh-backend-wallx/oeh_backend_wallx", package,
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.ckpt = self.tmp / "wallx-ckpt"
        write(self.ckpt / "checkpoint/model.safetensors", "w")
        write(self.ckpt / "checkpoint/normalizer_action.pth", "n")
        write(self.ckpt / ".cache/huggingface/download/x.lock", "volatile")
        text = SPEC.read_text(encoding="utf-8")
        for key, pin in self.pod["heads"].items():
            text = text.replace(PINS[key], pin)
        self.base = text
        text = text.replace(
            "  - {id: openwam_direct, role: direct, display_name: OpenWAM direct (official loop)}\n"
            "  - {id: openwam_oeh_review, role: oeh_review, display_name: OpenWAM reviewed by GPT-6 Astra through OEH (review mode)}\n",
            "  - {id: wallx_oeh_fast, role: oeh_fast, display_name: WallX alone through OEH (fast mode)}\n")
        text = text.replace("  compute: {concurrency: 1, policy_gpu: 0, env_gpu: 0}",
                            "  compute: {concurrency: 3, policy_gpu: 0, env_gpu: 0, serving: {mode: external, url: '%s'}}" % URL)
        text = text.replace("    templates:\n", "    backend: {plugin: wallx, url: '%s', ckpt_dir: %s, replan: 16, "
                            "model_id: WALL-OSS-1.0-lite (WallX)}\n    templates:\n" % (URL, self.ckpt), 1)
        import yaml
        data = yaml.safe_load(text)
        data["comparisons"] = []
        data["benchmarks"]["robodojo"]["first_decision_seconds"] = 60  # as the 5090 gen spec
        del data["review"]  # a fast-mode condition takes no review block (make_spec L0WX does the same)
        self.text = yaml.safe_dump(data, sort_keys=False)
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def compile(self, name, text):
        spec = write(self.tmp / f"{name}.yaml", text)
        return compile_matrix(spec, self.tmp / name, roots=self.pod["roots"], state=self.pod["state"], roles=["pilot"])

    def test_the_backend_config_freezes_wallx_identity_head_frames_and_external_serving(self):
        lock = self.compile("wallx", self.text)
        checkpoint, normalization = backend_checkpoint_identity(self.ckpt)
        case = lock["cases"][0]
        data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
        condition = data["conditions"]["wallx_oeh_fast"]
        self.assertEqual((condition["model"]["checkpoint_sha256"], condition["model"]["normalization_sha256"]),
                         (checkpoint, normalization))
        self.assertEqual(condition["model"]["model_id"], "WALL-OSS-1.0-lite (WallX)")
        self.assertEqual(condition["compute"]["serving"], {"mode": "external", "url": URL})
        self.assertFalse(serving.is_shared(condition["compute"]))
        env = data["launch_environment"]
        self.assertEqual(env["OEH_ACK_HEAD_FRAME"], "1")
        self.assertTrue(env["PYTHONPATH"].startswith(str(self.pod["oeh"] / "python/oeh-backend-wallx")))
        frozen = json.loads(Path(case["policy_configs"]["oeh_fast"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(frozen["backend"]["plugin"], "wallx")
        self.assertEqual((frozen["checkpoint_sha256"], frozen["normalization_sha256"]), (checkpoint, normalization))
        self.assertTrue(any("/oeh_backend_wallx/" in path for path in frozen["identity_files"]))
        # The plugin accepts the frozen config: the same identity rule on both sides.
        from oeh_backend_wallx import WallXBackend
        backend = WallXBackend(frozen, {"task_name": "x"}, client_factory=lambda url, attempt: None,
                               memory_factory=lambda capacity, key: None)
        self.assertEqual(backend.official_arguments()["url"], URL)

    def test_the_policy_server_loads_the_plugin_instead_of_openwam(self):
        lock = self.compile("wallx-model", self.text)
        path = lock["cases"][0]["policy_configs"]["oeh_fast"]["path"]
        reports = self.tmp / "reports"
        reports.mkdir()
        import oeh_backend_wallx
        from oeh_policy.model import Model
        with patch.dict(os.environ, {"OEH_POLICY_CONFIG": path, "OEH_EVAL_EVENTS": str(reports / "events.jsonl")}), \
                patch.object(oeh_backend_wallx, "_client", lambda url, attempt: object()), \
                patch("oeh_eval.runtime_config.report_policy") as report, \
                patch("oeh_policy.backends.openwam.official_arguments", side_effect=AssertionError("OpenWAM checked")):
            model = Model({"action_type": "ee", "task_name": "hang_mugs"})
        try:
            self.assertEqual(type(model.backend).__name__, "WallXBackend")
            args, kwargs = report.call_args
            self.assertEqual((args[0]["backend"], kwargs["entry"]), ("wallx", "model_backend_plugin"))
            # The plugin host's row for the class: backend.wallx, resolved through load_backend, no declared capabilities.
            self.assertEqual(model.backend_module.__name__, "oeh_policy.backends.classes")
            self.assertIsNone(model.capabilities)
        finally:
            model.close_episode()

    def test_without_a_backend_block_the_config_has_no_backend_and_no_head_frames(self):
        lock = self.compile("openwam", self.base)
        data = json.loads(Path(lock["cases"][0]["config"]).read_text(encoding="utf-8"))
        self.assertNotIn("OEH_ACK_HEAD_FRAME", data["launch_environment"])
        frozen = json.loads(Path(lock["cases"][0]["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
        self.assertNotIn("backend", frozen)

    def test_the_checkpoint_digest_skips_a_download_cache(self):
        before = backend_checkpoint_identity(self.ckpt)
        write(self.ckpt / ".cache/huggingface/download/other.metadata", "changes")
        self.assertEqual(backend_checkpoint_identity(self.ckpt), before)
        write(self.ckpt / "checkpoint/config.json", "{}")
        self.assertNotEqual(backend_checkpoint_identity(self.ckpt), before)

    def test_external_serving_takes_a_ws_url_and_nothing_else(self):
        self.assertEqual(serving.static_issues({"serving": {"mode": "external", "url": URL}, "concurrency": 3}, "xpolicylab"), [])
        self.assertTrue(serving.static_issues({"serving": {"mode": "external"}, "concurrency": 3}, "xpolicylab"))
        self.assertTrue(serving.static_issues({"serving": {"mode": "external", "url": "http://x", "manifest_root": "/"},
                                               "concurrency": 3}, "xpolicylab"))


if __name__ == "__main__":
    unittest.main()


def test_make_spec_wallx_per_task_levels_and_flags(tmp_path):
    import importlib.util, sys, yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    ref = root / "examples/matrix/robodojo-r2-generalization-5090.yaml"
    script = root / "ops/campaigns/review-ladder/make_spec.py"
    spec = importlib.util.spec_from_file_location("make_spec_wx", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def run(*args):
        out = tmp_path / f"s{len(list(tmp_path.iterdir()))}.yaml"
        sys.argv = ["make_spec.py", "--reference", str(ref), "--out", str(out), *args]
        mod.main()
        return out.read_bytes(), yaml.safe_load(out.read_text())

    base_bytes, base = run("--level", "L0WX")
    again, _ = run("--level", "L0WX")
    assert base_bytes == again  # no flags: same output
    assert "lossless" not in base["benchmarks"]["robodojo"]["backend"]
    for task, port in (("H", 21300), ("A", 21320), ("S", 21340)):
        _, s = run("--level", f"L0WX{task}")
        assert s["benchmarks"]["robodojo"]["backend"]["url"] == f"ws://127.0.0.1:{port}"
        assert s["defaults"]["compute"]["serving"]["url"] == f"ws://127.0.0.1:{port}"
        assert s["roots"]["oeh"].endswith(f"/oeh-L0WX{task}")
    _, s = run("--level", "L3WXA", "--backend-url", "ws://127.0.0.1:29999", "--backend-lossless")
    rd = s["benchmarks"]["robodojo"]["backend"]
    assert rd["url"] == "ws://127.0.0.1:29999" and rd["lossless"] is True
    assert s["defaults"]["compute"]["serving"]["url"] == "ws://127.0.0.1:29999"
    assert s["roots"]["oeh"].endswith("/oeh-L3WXA")


def test_make_spec_wallx_lossless_levels(tmp_path):
    import importlib.util, sys, yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_spec_wz", root / "ops/campaigns/review-ladder/make_spec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "z.yaml"
    sys.argv = ["make_spec.py", "--reference", str(root / "examples/matrix/robodojo-r2-generalization-5090.yaml"),
                "--out", str(out), "--level", "L0WXSZ"]
    mod.main()
    s = yaml.safe_load(out.read_text())
    assert s["benchmarks"]["robodojo"]["backend"] == {**s["benchmarks"]["robodojo"]["backend"], "lossless": True,
                                                      "url": "ws://127.0.0.1:21340"}
    assert s["roots"]["oeh"].endswith("/oeh-L0WXSZ")
    assert s["defaults"]["decision_seconds"] == 95 and s["benchmarks"]["robodojo"]["first_decision_seconds"] == 95


def test_make_spec_wallx_second_instance_levels(tmp_path):
    import importlib.util, sys, yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_spec_wz2", root / "ops/campaigns/review-ladder/make_spec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for task, port in (("H", 21000), ("A", 21020), ("S", 21040)):
        out = tmp_path / f"{task}.yaml"
        sys.argv = ["make_spec.py", "--reference", str(root / "examples/matrix/robodojo-r2-generalization-5090.yaml"),
                    "--out", str(out), "--level", f"L0WX{task}Z2"]
        mod.main()
        s = yaml.safe_load(out.read_text())
        rd = s["benchmarks"]["robodojo"]["backend"]
        assert rd["url"] == f"ws://127.0.0.1:{port}" and rd["lossless"] is True
        assert s["roots"]["oeh"].endswith(f"/oeh-L0WX{task}Z2")


def test_make_spec_wallx_local_instance_levels(tmp_path):
    import importlib.util, sys, yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_spec_wg", root / "ops/campaigns/review-ladder/make_spec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for level, port in (("L0WXG4Z", 22400), ("L0WXG5Z", 22500), ("L3WXG4Z", 22400)):
        out = tmp_path / f"{level}.yaml"
        sys.argv = ["make_spec.py", "--reference", str(root / "examples/matrix/robodojo-r2-generalization-5090.yaml"),
                    "--out", str(out), "--level", level]
        mod.main()
        s = yaml.safe_load(out.read_text())
        rd = s["benchmarks"]["robodojo"]["backend"]
        assert rd["url"] == f"ws://127.0.0.1:{port}" and rd["lossless"] is True
        assert s["roots"]["oeh"].endswith(f"/oeh-{level}")


def test_make_spec_unlimited_levels_add_only_the_step_limit_override(tmp_path):
    import importlib.util, sys, yaml
    import pytest
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("make_spec_wu", root / "ops/campaigns/review-ladder/make_spec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ref = root / "examples/matrix/robodojo-r2-generalization-5090.yaml"

    def run(*args):
        out = tmp_path / f"s{len(list(tmp_path.iterdir()))}.yaml"
        sys.argv = ["make_spec.py", "--reference", str(ref), "--out", str(out), *args]
        mod.main()
        return yaml.safe_load(out.read_text())

    for level in ("L0WXG4Z", "L3WXSZ2", "L0WX"):
        base, unlimited = run("--level", level), run("--level", level + "U")
        assert "step_limit_override" not in base["benchmarks"]["robodojo"]
        rd = unlimited["benchmarks"]["robodojo"]
        assert rd.pop("step_limit_override") == {"steps": 3000, "safety_cap": 3000}
        assert unlimited["roots"]["oeh"].endswith(f"/oeh-{level}U")
        assert unlimited["campaign_id"] == base["campaign_id"].replace(level, level + "U")
        for s in (base, unlimited):  # everything else is the base level's configuration
            s.pop("roots"), s.pop("campaign_id"), s.pop("state")
        assert unlimited == base
    assert run("--level", "L0WXG5Z", "--step-limit-override", "2000")["benchmarks"]["robodojo"][
        "step_limit_override"] == {"steps": 2000, "safety_cap": 3000}
    with pytest.raises(SystemExit):
        run("--level", "L0", "--step-limit-override", "2000")
