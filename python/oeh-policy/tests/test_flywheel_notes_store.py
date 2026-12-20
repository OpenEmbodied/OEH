"""exp/flywheel-rescue (e): the G7 read path (review.notes_store), ported from exp/gen-experience 9d994f45.

Same behaviour as tests/test_gen_notes_store.py there, on this branch's Context: with a sealed v2 store the first
packet carries the task's active lessons, the developer prompt gains the q2-experience section once, and identity.json
records the store and the prompt actually sent. Memory-mode Context keeps the notes in framework_context and in the
task background a staged recovery restores from. Without a store everything is byte for byte the base's.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oeh_policy import notes_store
from oeh_policy.contracts import digest, validate_review
from oeh_policy.llm_contract import interaction_contract, reference_section
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import runtime_prompt

from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions


def note(task, signature):
    return {"task": task, "signature": signature, "instead": "Check the measured pose before lifting.",
            "evidence": "One recorded attempt.", "status": "active", "layout": None, "source_attempt": None,
            "written_utc": "2026-10-22T00:00:00Z", "schema": "oeh.task_note.v2",
            "preconditions": "Both grippers are near the item.", "verification": "Read the next measured pose.",
            "not_applicable": "When nothing is held.", "epistemic_status": "hypothesis"}


def v2_store(root: Path, notes) -> str:
    root.mkdir()
    (root / "notes.jsonl").write_bytes(b"".join(notes_store._line(n) for n in notes))
    (root / "audit.json").write_text(json.dumps({"schema": "oeh.notes.audit.v2", "evidence": {"assets": []}}))
    (root / "store.json").write_text(json.dumps({"schema": "oeh.notes_store.v2"}))
    return notes_store.seal_store(root)


def student(packet, body):
    return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "go",
            **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0)}


async def run(config, observation, tmp_path, **review):
    teacher = FakeTeacher([student])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8, **review), ChunkBackend())
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
        teacher.close()
    identity = json.loads((Path(config["output"]) / "identity.json").read_text())
    return teacher, identity, runtime


async def test_first_packet_carries_the_tasks_lessons_and_the_prompt_the_experience_section(config, observation,
                                                                                            tmp_path):
    store = tmp_path / "store"
    sha = v2_store(store, [note("classify_objects_random", "Fingers close early."), note("make_kong", "Other task.")])
    teacher, identity, runtime = await run(config, observation, tmp_path,
        notes_store={"mode": "read_only", "path": str(store), "sha256": sha, "scope": "task"})
    first, second = (FakeTeacher.latest_packet(r) for r in teacher.requests[:2])
    assert [n["signature"] for n in first["task_notes"]] == ["Fingers close early."]  # _random stripped; one task only
    assert set(first["task_notes"][0]) == set(notes_store.V2_PACKET_KEYS)  # no layout, source or write time
    assert "task_notes" not in second  # first packet only
    prompt = teacher.requests[0]["input"][0]["content"]
    section = reference_section("q2-experience")
    runtime.notes, store_notes = None, runtime.notes
    assert prompt == runtime_prompt(runtime) + "\n" + section + "\n"  # the base prompt plus the section, once
    runtime.notes = store_notes
    assert identity["review"]["notes_store"] == {"path": str(store), "sha256": sha, "count": 2}
    recorded = identity["review"]["teacher_prompt"]["prompt_sha256"]
    assert recorded == digest(prompt)  # the prompt actually sent
    assert "reference_contract_sha256" in identity["review"]["teacher_prompt"]


async def test_without_a_store_prompt_packet_and_identity_are_the_bases(config, observation, tmp_path):
    teacher, identity, runtime = await run(config, observation, tmp_path)
    first = FakeTeacher.latest_packet(teacher.requests[0])
    assert "task_notes" not in first and runtime.notes is None
    assert teacher.requests[0]["input"][0]["content"] == runtime_prompt(runtime)
    assert "notes_store" not in identity["review"]
    assert "reference_contract_sha256" not in identity["review"]["teacher_prompt"]
    for planner in (False, True):
        assert "Q2 versioned exploration experience" not in interaction_contract(planner=planner)
        assert "Q2 versioned exploration experience" not in interaction_contract(task_tree=True, planner=planner)


async def test_a_changed_store_refuses_the_start(config, observation, tmp_path):
    store = tmp_path / "store"
    sha = v2_store(store, [note("classify_objects", "Fingers close early.")])
    (store / "audit.json").write_text(json.dumps({"schema": "oeh.notes.audit.v2", "evidence": {"assets": []},
                                                  "edited": True}))
    with pytest.raises(ValueError, match="hashes"):
        await run(config, observation, tmp_path,
                  notes_store={"mode": "read_only", "path": str(store), "sha256": sha, "scope": "task"})


@pytest.mark.parametrize("value, message", [
    ({"mode": "read_only", "path": "/s", "sha256": "0" * 64}, "takes exactly"),
    ({"mode": "write", "path": "/s", "sha256": "0" * 64, "scope": "task"}, "read_only"),
    ({"mode": "read_only", "path": "/s", "sha256": "abc", "scope": "task"}, "64 hex"),
    ({"mode": "read_only", "path": "/s", "sha256": "0" * 64, "scope": "layout"}, "scope"),
])
def test_review_notes_store_is_validated(value, message):
    with pytest.raises(ValueError, match=message):
        validate_review({"teacher": {"model": "m", "reasoning_effort": "high", "api_key_file": "/k"},
                         "notes_store": value})


def test_memory_context_keeps_notes_in_framework_and_task_background():
    from oeh_policy.context.state_context import model_context
    from oeh_policy.memory.task_desc import TaskDesc
    notes = [{"signature": "s", "instead": "i", "evidence": "e", "status": "active"}]
    runtime = SimpleNamespace(cfg={"mode": "planner", "review": {}}, episode_id="e",
                              method=SimpleNamespace(limits={"student_max_steps": 4}))
    with_notes = model_context(runtime, {"request_id": "r", "task_notes": notes})
    without = model_context(runtime, {"request_id": "r"})
    assert with_notes["framework_context"]["task_notes"] == notes
    assert "task_notes" not in without["framework_context"]
    store = TaskDesc.__new__(TaskDesc)
    store.rows = []
    store.latest = lambda: store.rows[-1] if store.rows else None
    store.append = lambda value, time_s=None: store.rows.append(value)
    store.observe({"instruction": "x"})
    assert store.get() == {"instruction": "x"}  # no notes key without a store
    store.observe({"instruction": "x", "task_notes": notes})
    assert store.get() == {"instruction": "x", "task_notes": notes}
