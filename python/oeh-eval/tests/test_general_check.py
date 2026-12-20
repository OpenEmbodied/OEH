"""scripts/check-general.py: it passes on the trunk, and each check fails when what it guards against is put in."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/check-general.py"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_general", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_trunk_passes_every_check():
    result = subprocess.run([sys.executable, str(SCRIPT), "--json"], capture_output=True, text=True)
    report = json.loads(result.stdout)
    assert [item["check"] for item in report] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert result.returncode == 0 and all(item["ok"] for item in report), [item for item in report if not item["ok"]]
    [one] = [item for item in report if item["check"] == 2]
    assert len(one["detail"]["config_sha256"]) == 1 and one["detail"]["tasks"] >= 46


def test_a_task_name_or_an_old_recipe_key_in_a_shown_text_fails_the_name_check(check, monkeypatch):
    task = sorted(json.loads(check.SHIM.read_text(encoding="utf-8"))["tasks"])[0]
    texts = check.shown_texts()
    monkeypatch.setattr(check, "shown_texts", lambda: {**texts, "prompt": texts["prompt"] + f"\nFor {task}, go left first."})
    assert any("task name" in problem for problem in check.check_names())
    monkeypatch.setattr(check, "shown_texts", lambda: {**texts, "prompt": texts["prompt"] + "\ncase x__standard__g0__l3"})
    assert any("layout or seed id" in problem for problem in check.check_names())


def test_a_number_outside_the_ledger_fails_the_number_check(check, monkeypatch):
    texts = check.shown_texts()
    monkeypatch.setattr(check, "shown_texts", lambda: {**texts, "prompt": texts["prompt"] + "\nStay within 0.15 m and 20 degrees."})
    problems = check.check_numbers()
    assert any("0.15 m" in problem for problem in problems) and any("20 degrees" in problem for problem in problems)


def test_a_ledger_row_with_another_source_fails(check, monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.md"
    ledger.write_text(check.LEDGER.read_text(encoding="utf-8")
                      + "\n| `x.FROM_A_TASK` | 0.07 | m | nowhere | task scene | measured in one task |\n", encoding="utf-8")
    monkeypatch.setattr(check, "LEDGER", ledger)
    assert any("x.FROM_A_TASK" in problem and "source" in problem for problem in check.check_numbers())


def test_a_robot_public_description_without_file_and_version_fails(check, monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.md"
    ledger.write_text(check.LEDGER.read_text(encoding="utf-8")
                      + "\n| `x.CAMERA_FOCAL` | 300 | px | nowhere | robot public description | the earlier code had it |\n",
                      encoding="utf-8")
    monkeypatch.setattr(check, "LEDGER", ledger)
    assert any("x.CAMERA_FOCAL" in problem and "file name and version" in problem for problem in check.check_numbers())


def test_steps_remaining_in_a_shown_text_or_a_read_of_the_environment_fails_the_boundary_check(check, monkeypatch, tmp_path):
    texts = check.shown_texts()
    monkeypatch.setattr(check, "shown_texts", lambda: {**texts, "prompt": texts["prompt"] + "\nWatch remaining_steps."})
    assert any("remaining_steps" in problem for problem in check.check_boundary())
    monkeypatch.setattr(check, "shown_texts", lambda: texts)
    assert check.check_boundary() == []
    policy = tmp_path / "oeh_policy"
    import shutil
    shutil.copytree(check.POLICY, policy, ignore=shutil.ignore_patterns("__pycache__", "*.json", "teacher", "memory", "context", "perception"))
    deploy = policy / "deploy.py"
    deploy.write_text(deploy.read_text(encoding="utf-8").replace(
        "    report_env(task_env)\n", "    report_env(task_env)\n    left = task_env.step_lim - task_env.take_action_cnt[0]\n"), encoding="utf-8")
    monkeypatch.setattr(check, "POLICY", policy)
    problems = check.check_boundary()
    assert any("reads .step_lim of the environment object" in problem for problem in problems)


def test_truth_in_a_spec_fails_the_truth_check(check, monkeypatch):
    make, specs = check.system_specs()
    spec = json.loads(json.dumps(specs[("system", "generalization")]))
    spec["benchmarks"]["robodojo"]["launch_environment"]["OEH_SCORE_DIAGNOSTICS"] = "1"
    spec["review"]["takeover_program"]["recipes"] = {"a": "b"}
    monkeypatch.setattr(check, "system_specs", lambda: (make, {("system", "generalization"): spec}))
    problems = check.check_no_truth()
    assert any("OEH_SCORE_DIAGNOSTICS" in problem for problem in problems) and any("recipes" in problem for problem in problems)


def test_a_per_task_import_or_a_data_file_fails_the_asset_check(check, monkeypatch, tmp_path):
    files = check.general_files()
    source = tmp_path / "probe.py"
    source.write_text("from oeh_policy import rescue_arrange\n", encoding="utf-8")
    monkeypatch.setattr(check, "general_files", lambda: [*files, source])
    data = tmp_path / "shapes.json"
    data.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(check, "general_files", lambda: [*files, source, data])
    problems = check.check_no_assets()
    assert any("imports oeh_policy.rescue_arrange" in problem for problem in problems)
    assert any("a data file in the profile's package" in problem for problem in problems)


def test_a_missing_card_fails_the_card_check(check, monkeypatch, tmp_path):
    for card in check.CARDS.glob("*.md"):
        if card.stem != "locate":
            (tmp_path / card.name).write_text(card.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(check, "CARDS", tmp_path)
    assert any("no skill card for locate" in problem for problem in check.check_cards())


def test_something_carried_between_episodes_fails_the_fresh_check(check, monkeypatch):
    make, specs = check.system_specs()
    spec = json.loads(json.dumps(specs[("system", "generalization")]))
    spec["review"]["notes_store"] = {"path": "/x"}
    monkeypatch.setattr(check, "system_specs", lambda: (make, {("system", "generalization"): spec}))
    assert any("notes_store" in problem for problem in check.check_fresh())
