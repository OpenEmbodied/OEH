"""LIBERO-Pro's policy-side identity: the LIBERO loop's sources, LIBERO-Pro's runnable suites and the step budget,
and its review condition: the LIBERO family's single-arm review port with LIBERO-Pro's own teacher prompt set.

LIBERO-Pro runs OpenWAM's pinned LIBERO loop (benchmarks/libero) on its perturbed suites, so its frozen config hashes
that folder and accepts exactly the perturbed suites the loop can deliver, each at the pinned policy_config.yml's
top-level max_steps (it names only the base suites), with LIBERO's seed and RNG mode.
"""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from oeh_policy import teacher
from oeh_policy.contracts import digest
from oeh_policy.libero_boundary import BENCHMARKS
from oeh_policy.libero_config import BASE_SUITES, PRO_SUITES, check as check_frozen, freeze
from oeh_policy.libero_review import LiberoReviewMethod
from oeh_policy.libero_runtime import LiberoBackend, LiberoContract

from libero_fixtures import mirror_convert

TASK = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LOOP = ["single_eval.py", "openwam2libero_interface.py", "policy_config.yml"]
SHARED = ["benchmarks/utils/client.py", "benchmarks/utils/transport.py", "benchmarks/utils/action_conversion.py",
          "openwam/deploy/server.py", "openwam/deploy/obs_preprocess.py", "openwam/deploy/policy.py"]


def _commit(root: Path) -> None:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "fixture"], check=True)


@pytest.fixture
def template(tmp_path):
    """A template (LIBERO-Pro's fast one by default) filled with synthetic sources, checkpoint and kernel."""
    source, bench, ckpt = tmp_path / "OpenWAM", tmp_path / "LIBERO-PRO", tmp_path / "checkpoint"
    folder = f"benchmarks/{BENCHMARKS['libero_pro']}"
    for name in [f"{folder}/{item}" for item in LOOP] + SHARED:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(f"synthetic fixture: {name}\n")
    (bench / "libero").mkdir(parents=True)
    (bench / "libero/README").write_text("synthetic LIBERO-PRO checkout\n")
    for root in (source, bench):
        _commit(root)
    ckpt.mkdir()
    (ckpt / "checkpoint_step_10690.safetensors").write_bytes(b"synthetic checkpoint")
    (ckpt / "normalization_stats.npy").write_bytes(b"synthetic stats")
    (ckpt / "config.yaml").write_text("synthetic training config\n")
    (tmp_path / "deploy.yaml").write_text("synthetic deploy config\n")
    (tmp_path / "oeh").write_bytes(b"synthetic kernel")

    def fill(name: str = "libero-pro-fast", **native) -> dict:
        cfg = json.loads((EXAMPLES / f"{name}.template.json").read_text())
        cfg.update(source_root=str(source), benchmark_root=str(bench), checkpoint_dir=str(ckpt),
                   official_deploy_config=str(tmp_path / "deploy.yaml"),
                   official_client_config=str(source / folder / "policy_config.yml"), kernel=str(tmp_path / "oeh"),
                   output=str(tmp_path / "attempt"), compute={"device": "cpu", "gpu": "synthetic",
                                                             "server_env": "synthetic"})
        cfg["native"].update(native)
        cfg["native_step_limit"] = cfg["native"]["max_steps"]
        return cfg
    return fill


def test_the_pro_template_freezes_on_the_libero_loop(template):
    frozen = freeze(template())
    check_frozen(frozen)
    assert (frozen["benchmark"], frozen["mode"], frozen["embodiment"]) == ("libero_pro", "fast", "single_arm_eef")
    assert (frozen["native"]["suite"], frozen["native"]["max_steps"], frozen["native"]["seed"]) == \
        ("libero_spatial_object", 600, 42)
    assert {f"benchmarks/libero/{name}" for name in LOOP} <= set(frozen["source_hashes"])
    assert frozen["identity_files"][frozen["official_client_config"]] == \
        frozen["source_hashes"]["benchmarks/libero/policy_config.yml"]
    for name in ("libero_pro", "libero-pro"):
        contract = LiberoContract(name)
        assert contract.benchmark == "libero_pro"
        assert contract.validate_config(frozen)["benchmark"] == "libero_pro"
    with pytest.raises(ValueError, match="benchmark identity mismatch"):
        LiberoContract("libero").validate_config(frozen)  # one benchmark's config never serves another


def test_every_runnable_perturbed_suite_freezes_at_600_steps_and_nothing_else_does(template):
    assert PRO_SUITES == {f"{base}_{kind}": 600 for base in BASE_SUITES for kind in ("object", "swap")}
    for suite in PRO_SUITES:
        assert freeze(template(suite=suite, task_id=9))["native"]["suite"] == suite
    for suite, steps in (("libero_spatial", 600), ("libero_10", 700), ("libero_10_swap", 700),
                         ("libero_goal_lan", 600), ("libero_object_task", 600), ("libero_90_object", 600)):
        with pytest.raises(ValueError, match="released suite step budget mismatch"):
            freeze(template(suite=suite, max_steps=steps))


def test_libero_pro_keeps_libero_s_seed_and_libero_keeps_its_four_suites(template):
    with pytest.raises(ValueError, match="seed/RNG protocol mismatch"):
        freeze(template(seed=10000, rng_mode="official_global"))
    assert BASE_SUITES == {"libero_spatial": 600, "libero_object": 600, "libero_goal": 600, "libero_10": 700}
    assert freeze(template("libero-fast", suite="libero_10", max_steps=700))["benchmark"] == "libero"
    with pytest.raises(ValueError, match="released suite step budget mismatch"):
        freeze(template("libero-fast", suite="libero_spatial_swap"))


def review_template(template, robosuite_python, **review) -> dict:
    """LIBERO-Pro's review template on the synthetic sources, with the stand-in LIBERO interpreter."""
    cfg = template("libero-pro-review")
    cfg["osc_controller"] = {"python": str(robosuite_python)}
    cfg["review"].update(review)
    return cfg


def test_the_review_template_freezes_with_libero_pro_s_own_prompt_set(template, robosuite_python):
    cfg = review_template(template, robosuite_python)
    frozen = freeze(cfg)
    check_frozen(frozen)
    assert (frozen["benchmark"], frozen["mode"], frozen["max_chunk_steps"], frozen["decision_seconds"]) == \
        ("libero_pro", "review", 10, 60)
    assert (frozen["review"]["task"], frozen["review"]["control_hz"], frozen["review"]["first_call_extra_seconds"]) == \
        (TASK, 20, 185)
    assert (frozen["native"]["suite"], frozen["native_step_limit"]) == ("libero_spatial_object", 600)
    assert frozen["osc_controller"]["output_max"] == [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]
    prompts = {str(path) for path in teacher.prompt_files("libero_pro").values()}
    prompts.add(str(teacher.prompt_dir("libero_pro") / "task_context.json"))
    teacher_files = {path for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path}
    assert teacher_files == prompts  # LIBERO-Pro's own files and the shared gate prompt, nothing of LIBERO-Plus
    for name in ("libero_pro", "libero-pro"):
        contract = LiberoContract(name)
        assert contract.validate_config(frozen)["mode"] == "review" and contract.candidate_rows == 10
        assert isinstance(contract.make_method(frozen, LiberoBackend(None, mirror_convert)), LiberoReviewMethod)
    with pytest.raises(ValueError, match="benchmark identity mismatch"):
        LiberoContract("libero_plus").validate_config(frozen)
    # A task without a note would reach the teacher with no task context and no error.
    with pytest.raises(ValueError, match="has no note in the libero_pro teacher's task_context.json"):
        freeze({**cfg, "review": {**cfg["review"], "task": "pick_up_the_black_bowl_table_14"}})
    with pytest.raises(ValueError, match="review.guard is calibrated on RoboDojo"):
        freeze({**cfg, "review": {**cfg["review"], "guard": {}}})
    with pytest.raises(ValueError, match="channel brain runs on RoboDojo only"):
        freeze({**cfg, "review": {**cfg["review"], "teacher": {**cfg["review"]["teacher"], "channel": "brain"}}})


def test_the_prompt_set_is_libero_pro_s_with_the_shared_gate_and_goal_only_notes():
    text = teacher.prompt_text(None, "libero_pro")
    assert "LIBERO-Pro hybrid policy agent" in text and "# Unchanged baseline gate prompt" in text
    assert "LIBERO-Plus" not in text and "RoboDojo dual" not in text
    assert teacher.prompt_files("libero_pro")["gate_prompt.md"] == teacher.prompt_files("libero_plus")["gate_prompt.md"]
    notes = json.loads((teacher.prompt_dir("libero_pro") / "task_context.json").read_text())["notes"]
    plus = json.loads((teacher.prompt_dir("libero_plus") / "task_context.json").read_text())["notes"]
    assert set(notes) == set(plus) and len(notes) == 40  # the same 40 base tasks, each note written for LIBERO-Pro
    context = teacher.task_context("STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
                                   "libero_pro")
    assert "the instruction calls the book" in context["process"] and "requires_arm_return" not in context
    assert teacher.task_context(None, "libero_pro") is None
    identity = teacher.prompt_identity(None, "libero_pro", ("left",))
    assert identity["prompt_sha256"] != teacher.prompt_identity(None, "libero_plus", ("left",))["prompt_sha256"]
    assert identity["tool_sha256"] == teacher.prompt_identity(None, "libero_plus", ("left",))["tool_sha256"]


def test_the_server_prestarts_the_teacher_with_libero_pro_s_prompt(monkeypatch):
    from oeh_policy import codex_teacher
    from oeh_policy.libero_server import teacher_prestart
    started = []
    monkeypatch.setattr(codex_teacher, "prestart", lambda cfg, prompt: started.append((cfg, prompt)) or "start")
    codex = {"api": "codex_app_server", "model": "m"}
    assert teacher_prestart({"mode": "review", "benchmark": "libero_pro", "review": {"teacher": codex}}) == "start"
    assert started == [(codex, teacher.prompt_text(None, "libero_pro"))]


async def test_libero_pro_review_on_the_real_kernel(template, robosuite_python, monkeypatch, tmp_path):
    """LiberoService with a frozen LIBERO-Pro review config: the teacher gets LIBERO-Pro's prompt and the base task's
    goal-only note, and OpenWAM's official chunk runs unchanged when the teacher accepts it."""
    from oeh_policy.evidence import validate_attempt
    from oeh_policy.libero_server import LiberoService
    from test_libero_boundary import _png
    from test_libero_review import Arm, Official, one_arm_fields
    from test_review_mode import KEY, FakeTeacher, assessment

    kernel = os.environ.get("OEH_TEST_KERNEL")
    if not kernel:
        pytest.skip("real kernel binary not supplied")

    def student(packet, body):
        return {"request_id": packet["request_id"], "mode": "student", "steps": 10, "reason": "aligned",
                **one_arm_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}

    teacher_api = FakeTeacher([student, student])
    key = tmp_path / "secrets" / "openai.env"
    key.parent.mkdir()
    key.write_text(f"OPENAI_API_KEY={KEY}\n")
    cfg = review_template(template, robosuite_python, call_seconds=10, hold_reserve_s=1, teacher_max_wait_s=30,
                          turn_seconds=200, first_call_extra_seconds=0,
                          teacher={"model": "synthetic-teacher", "reasoning_effort": "high", "api_key_file": str(key),
                                   "base_url": teacher_api.url, "request_timeout_s": 10, "max_attempts": 1,
                                   "retry_delays_s": [0], "prices_usd_per_million": {"input": 10, "cached_input": 1,
                                                                                     "output": 50}})
    cfg["kernel"] = kernel
    frozen = freeze(cfg)
    monkeypatch.setattr("oeh_policy.libero_server.load_official_conversion", lambda *args: mirror_convert)
    official = Official()
    service = LiberoService(frozen, official_server=official)
    arm = Arm([0, 0, 1.0])
    view = _png()
    executed, steps = [], 20
    try:
        await service.reset()
        for step in range(steps):
            response = await service.predict({"type": "obs", "images": {"head_camera": view,
                                              "left_wrist_camera": view}, "prompt": TASK.replace("_", " "),
                                              "state": arm.state(), "oracle_success": "SECRET"})
            native = mirror_convert(np.asarray(response["action"], dtype=np.float32))
            arm.step(native)
            executed.append(native.tolist())
            state = arm.state()
            ack = await service.receipt({"type": "oeh_receipt", "ticket": response["oeh_ticket"],
                                         "action": native.tolist(), "terminal": step == steps - 1, "state": state,
                                         "state_sha256": digest(state)})
            assert ack["type"] == "oeh_receipt_ack"
    finally:
        await service.close("synthetic_test_end")
        teacher_api.close()
    # Both decisions accepted OpenWAM's ten rows, unchanged (the official chunk after one reset).
    assert [round(row[0], 6) for row in executed[:10]] == pytest.approx([.01 * i for i in range(1, 11)])
    packets = [FakeTeacher.latest_packet(body) for body in teacher_api.requests]
    first = packets[0]
    assert first["task_context"] == {"task": TASK, "process": teacher.task_context(TASK, "libero_pro")["process"]}
    assert first["max_episode_steps"] == 600 and set(first["current_eef"]) == {"left"}
    assert first["instruction"] == TASK.replace("_", " ")
    request = json.dumps(teacher_api.requests[0])
    assert "LIBERO-Pro hybrid policy agent" in request and "LIBERO-Plus" not in request
    assert "SECRET" not in json.dumps(teacher_api.requests)
    report = validate_attempt(Path(frozen["output"]))
    assert report["integrity_ok"], report
    assert report["executed_steps"] == steps
