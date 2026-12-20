"""LIBERO's review condition: the LIBERO family's single-arm review port with LIBERO's own teacher prompt set.

LIBERO runs OpenWAM's pinned LIBERO loop (benchmarks/libero) on its four suites, as LIBERO-Pro does on its perturbed
ones, so the review template is LIBERO-Pro's on the base suites with LIBERO's prompt set (teacher/libero/): the
LIBERO-Plus prompt without its perturbations, and one goal note per task keyed by its task_name.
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
from oeh_policy.libero_config import check as check_frozen, freeze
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
def review_template(tmp_path, robosuite_python):
    """LIBERO's review template filled with synthetic sources, checkpoint and kernel, and the stand-in LIBERO
    interpreter for the OSC scale."""
    source, bench, ckpt = tmp_path / "OpenWAM", tmp_path / "LIBERO", tmp_path / "checkpoint"
    folder = f"benchmarks/{BENCHMARKS['libero']}"
    for name in [f"{folder}/{item}" for item in LOOP] + SHARED:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(f"synthetic fixture: {name}\n")
    (bench / "libero").mkdir(parents=True)
    (bench / "libero/README").write_text("synthetic LIBERO checkout\n")
    for root in (source, bench):
        _commit(root)
    ckpt.mkdir()
    (ckpt / "checkpoint_step_10690.safetensors").write_bytes(b"synthetic checkpoint")
    (ckpt / "normalization_stats.npy").write_bytes(b"synthetic stats")
    (ckpt / "config.yaml").write_text("synthetic training config\n")
    (tmp_path / "deploy.yaml").write_text("synthetic deploy config\n")
    (tmp_path / "oeh").write_bytes(b"synthetic kernel")

    def fill(**review) -> dict:
        cfg = json.loads((EXAMPLES / "libero-review.template.json").read_text())
        cfg.update(source_root=str(source), benchmark_root=str(bench), checkpoint_dir=str(ckpt),
                   official_deploy_config=str(tmp_path / "deploy.yaml"),
                   official_client_config=str(source / folder / "policy_config.yml"), kernel=str(tmp_path / "oeh"),
                   output=str(tmp_path / "attempt"), compute={"device": "cpu", "gpu": "synthetic",
                                                             "server_env": "synthetic"})
        cfg["osc_controller"] = {"python": str(robosuite_python)}
        cfg["review"].update(review)
        return cfg
    return fill


def test_the_review_template_freezes_with_libero_s_own_prompt_set(review_template):
    cfg = review_template()
    frozen = freeze(cfg)
    check_frozen(frozen)
    assert (frozen["benchmark"], frozen["mode"], frozen["max_chunk_steps"], frozen["decision_seconds"]) == \
        ("libero", "review", 10, 60)
    assert (frozen["review"]["task"], frozen["review"]["control_hz"], frozen["review"]["first_call_extra_seconds"]) == \
        (TASK, 20, 185)
    assert (frozen["native"]["suite"], frozen["native"]["task_id"], frozen["native_step_limit"],
            frozen["native"]["seed"], frozen["native"]["rng_mode"]) == ("libero_spatial", 0, 600, 42, "environment")
    assert {f"benchmarks/libero/{name}" for name in LOOP} <= set(frozen["source_hashes"])
    assert frozen["osc_controller"]["output_max"] == [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]
    prompts = {str(path) for path in teacher.prompt_files("libero").values()}
    prompts.add(str(teacher.prompt_dir("libero") / "task_context.json"))
    teacher_files = {path for path in frozen["identity_files"] if "/oeh_policy/teacher/" in path}
    assert teacher_files == prompts  # LIBERO's own files and the shared gate prompt, nothing of LIBERO-Plus or -Pro
    contract = LiberoContract("libero")
    assert contract.validate_config(frozen)["mode"] == "review" and contract.candidate_rows == 10
    assert isinstance(contract.make_method(frozen, LiberoBackend(None, mirror_convert)), LiberoReviewMethod)
    for other in ("libero_plus", "libero_pro"):
        with pytest.raises(ValueError, match="benchmark identity mismatch"):
            LiberoContract(other).validate_config(frozen)  # one benchmark's config never serves another
    # A task without a note would reach the teacher with no task context and no error.
    with pytest.raises(ValueError, match="has no note in the libero teacher's task_context.json"):
        freeze({**cfg, "review": {**cfg["review"], "task": "pick_up_the_black_bowl_table_14"}})
    with pytest.raises(ValueError, match="review.guard is calibrated on RoboDojo"):
        freeze({**cfg, "review": {**cfg["review"], "guard": {}}})
    with pytest.raises(ValueError, match="channel brain runs on RoboDojo only"):
        freeze({**cfg, "review": {**cfg["review"], "teacher": {**cfg["review"]["teacher"], "channel": "brain"}}})
    with pytest.raises(ValueError, match="released suite step budget mismatch"):
        freeze({**cfg, "native": {**cfg["native"], "suite": "libero_10"}})  # libero_10 runs 700 steps


def test_the_template_is_libero_pro_s_on_the_base_suites():
    """One review configuration for the LIBERO family: only what names the benchmark, its checkout and its sources
    differs from LIBERO-Pro's template (both run OpenWAM's benchmarks/libero loop)."""
    base = json.loads((EXAMPLES / "libero-review.template.json").read_text())
    pro = json.loads((EXAMPLES / "libero-pro-review.template.json").read_text())
    differs = {key for key in set(base) | set(pro) if base.get(key) != pro.get(key)}
    assert differs == {"benchmark", "benchmark_root", "output", "max_chunk_steps_source", "review_source",
                       "review_workspace", "osc_controller", "native"}
    assert base["official_client_config"] == pro["official_client_config"]
    assert base["review_workspace"]["workspace_bounds_m"] == pro["review_workspace"]["workspace_bounds_m"]
    assert {key for key in base["native"] if base["native"][key] != pro["native"][key]} == {"suite"}
    assert base["osc_controller"] == {"python": "/workspace/oeh-campaign/envs/libero/bin/python"}


def test_the_prompt_set_is_libero_s_with_the_shared_gate_and_a_note_per_task():
    text = teacher.prompt_text(None, "libero")
    assert "LIBERO hybrid policy agent" in text and "# Unchanged baseline gate prompt" in text
    for word in ("LIBERO-Plus", "LIBERO-Pro", "variant", "RoboDojo dual"):  # no perturbation is described
        assert word not in text, word
    assert teacher.prompt_files("libero")["gate_prompt.md"] == teacher.prompt_files("libero_plus")["gate_prompt.md"]
    notes = json.loads((teacher.prompt_dir("libero") / "task_context.json").read_text())["notes"]
    plus = json.loads((teacher.prompt_dir("libero_plus") / "task_context.json").read_text())["notes"]
    assert list(notes) == list(plus)  # the same 40 base tasks, in the same order, each note written for LIBERO
    context = teacher.task_context(TASK, "libero")
    assert context == {"task": TASK, "process": notes[TASK]} and "within about 3 cm" in context["process"]
    assert teacher.task_context(None, "libero") is None
    identity = teacher.prompt_identity(None, "libero", ("left",))
    for other in ("libero_plus", "libero_pro"):
        assert identity["prompt_sha256"] != teacher.prompt_identity(None, other, ("left",))["prompt_sha256"]
        assert identity["tool_sha256"] == teacher.prompt_identity(None, other, ("left",))["tool_sha256"]


def test_the_contract_says_what_every_number_means():
    """The contract lines the teacher needs to read a pose, a view and a proposal row (docs/benchmark-adapters/
    libero.md lists where each is verified upstream)."""
    context, skill = (" ".join((teacher.prompt_dir("libero") / name).read_text().split())
                      for name in ("teacher_context.md", "SKILL.md"))
    for phrase in ("20 Hz (0.05 s per native step)", "at most 5 cm and 0.5 rad per step", "`agentview`",
                   "`eye_in_hand`", "shown upright as the cameras see them", "+x points forward from the robot's base",
                   "+y to the robot's left", "+z up", "quaternion wxyz", "x between -0.75 and -0.5 m",
                   "the image's right is the robot's left (+y)", "LIBERO reads only which side of 0.5",
                   "an eighth of the full travel", "controller goals chained from the measured pose",
                   "Spatial 99.6 %, Object 99.6 %, Goal 99.8 % and Long (LIBERO-10) 98.2 %, 99.3 % on average"):
        assert phrase in context, phrase
    for phrase in ("600 steps, 700 on the long LIBERO-10 tasks", "goal predicates after every step",
                   "1 = 8 cm, fully open", "one of the task's 50 fixed initial states", "Nothing is perturbed"):
        assert phrase in skill, phrase


def test_the_server_prestarts_the_teacher_with_libero_s_prompt(monkeypatch):
    from oeh_policy import codex_teacher
    from oeh_policy.libero_server import teacher_prestart
    started = []
    monkeypatch.setattr(codex_teacher, "prestart", lambda cfg, prompt: started.append((cfg, prompt)) or "start")
    codex = {"api": "codex_app_server", "model": "m"}
    assert teacher_prestart({"mode": "review", "benchmark": "libero", "review": {"teacher": codex}}) == "start"
    assert started == [(codex, teacher.prompt_text(None, "libero"))]


async def test_libero_review_on_the_real_kernel(review_template, monkeypatch, tmp_path):
    """LiberoService with a frozen LIBERO review config: the teacher gets LIBERO's prompt and the task's note, and
    OpenWAM's official chunk runs unchanged when the teacher accepts it."""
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
    cfg = review_template(call_seconds=10, hold_reserve_s=1, teacher_max_wait_s=30, turn_seconds=200,
                          first_call_extra_seconds=0,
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
    assert first["task_context"] == {"task": TASK, "process": teacher.task_context(TASK, "libero")["process"]}
    assert first["max_episode_steps"] == 600 and set(first["current_eef"]) == {"left"}
    assert first["instruction"] == TASK.replace("_", " ")
    request = json.dumps(teacher_api.requests[0])
    assert "LIBERO hybrid policy agent" in request
    assert "LIBERO-Plus" not in request and "LIBERO-Pro" not in request
    assert "SECRET" not in json.dumps(teacher_api.requests)
    report = validate_attempt(Path(frozen["output"]))
    assert report["integrity_ok"], report
    assert report["executed_steps"] == steps
