"""exp/flywheel-rescue (d): review.decision_refs records which experience note or rescue function a decision used.

The host strips the list before existing validation/dispatch and records it as a `decision_refs` event with a host
check (note delivered this episode; function defined by an authorized cell). Absent: no schema/prompt/packet change.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oeh_policy import flywheel_refs
from oeh_policy.contracts import validate_review
from oeh_policy.llm_contract import interaction_contract, reference_section
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import runtime_prompt, runtime_tool

from test_flywheel_notes_store import note, v2_store
from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions


class Recorder(SimpleNamespace):
    def emit(self, kind, payload):
        self.events.append((kind, payload))


def test_extract_strips_refs_and_records_host_checks():
    runtime = Recorder(events=[], gate=SimpleNamespace(step=3),
                       flywheel_delivered_notes=[{'note_id': 'note-0'}])
    flywheel_refs.record_cell(runtime, 'cell-1', 'def regrasp(x):\n    return x\nresult=regrasp(1)')
    arguments = {'action': {'mode': 'hold'}, 'decision_refs': [
        {'kind': 'experience_note', 'id': 'note-0', 'why_applicable': 'both grippers near the cloth'},
        {'kind': 'experience_note', 'id': 'note-9', 'why_applicable': 'x'},
        {'kind': 'rescue_function', 'id': 'regrasp', 'why_applicable': 'slipped corner'},
        {'kind': 'rescue_function', 'id': 'unknown_fn', 'why_applicable': 'x'}]}
    stripped = flywheel_refs.extract(runtime, arguments, {'request_id': 'r', 'decision': 2}, 'call-7')
    assert stripped == {'action': {'mode': 'hold'}} and 'decision_refs' in arguments  # input not mutated
    [(kind, payload)] = runtime.events
    assert kind == 'decision_refs' and payload['call_id'] == 'call-7' and payload['native_step'] == 3
    assert [r['host_check'] for r in payload['refs']] == [
        'delivered_this_episode', 'unknown_note_id', 'defined_by_authorized_cell', 'not_defined_by_any_authorized_cell']
    assert runtime.flywheel_cell_functions == {'regrasp': 'cell-1'}


@pytest.mark.parametrize('refs', [None, {}, [{'kind': 'note', 'id': 'n', 'why_applicable': 'x'}],
                                  [{'kind': 'experience_note', 'id': '', 'why_applicable': 'x'}],
                                  [{'kind': 'experience_note', 'id': 'n'}],
                                  [{'kind': 'experience_note', 'id': 'n', 'why_applicable': 'x', 'extra': 1}],
                                  [{'kind': 'experience_note', 'id': 'n', 'why_applicable': 'x'}] * 9])
def test_malformed_refs_are_refused_before_anything_is_recorded(refs):
    runtime = Recorder(events=[])
    arguments = {'action': {}} if refs is None else {'action': {}, 'decision_refs': refs}
    with pytest.raises(ValueError, match='decision_refs'):
        flywheel_refs.extract(runtime, arguments, {}, 'c')
    assert runtime.events == []


def test_config_needs_a_store_or_cells_and_the_python_channel():
    teacher = {"model": "m", "reasoning_effort": "high", "api_key_file": "/k",
               "prices_usd_per_million": {"input": 1, "cached_input": 1, "output": 1}}
    assert 'decision_refs' in validate_review({"teacher": teacher, "decision_refs": True})
    for review, message in (({'decision_refs': 1}, 'boolean'), ({'decision_refs': True}, 'needs'),
                            ({'decision_refs': True, 'planner_python_cells': True, 'teacher': {'channel': 'brain'}},
                             'python teacher channel')):
        with pytest.raises(ValueError, match=message):
            flywheel_refs.validate_config({'review': review})
    flywheel_refs.validate_config({'review': {'decision_refs': True, 'planner_python_cells': True}})
    flywheel_refs.validate_config({'review': {}})


def test_section_is_stripped_from_the_shared_contract():
    for planner in (False, True):
        assert 'Decision references' not in interaction_contract(planner=planner)
    assert reference_section('decision-refs').startswith('## Decision references')


def student_with_refs(packet, body):
    refs = ([{'kind': 'experience_note', 'id': packet['task_notes'][0]['note_id'],
              'why_applicable': 'Both grippers are near the item.'}] if 'task_notes' in packet else [])
    return {"request_id": packet["request_id"], "mode": "student", "steps": 4, "reason": "go",
            **empty_fields(packet), "assessment": assessment(first=packet["decision"] == 0), "decision_refs": refs}


async def test_review_episode_delivers_note_ids_records_refs_and_executes_unchanged(config, observation, tmp_path):
    store = tmp_path / "store"
    sha = v2_store(store, [note("make_kong", "Other task."), note("classify_objects", "Fingers close early.")])
    teacher = FakeTeacher([student_with_refs])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8, decision_refs=True,
        notes_store={"mode": "read_only", "path": str(store), "sha256": sha, "scope": "task"}), ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
        teacher.close()
    first = FakeTeacher.latest_packet(teacher.requests[0])
    assert [n['note_id'] for n in first['task_notes']] == ['note-1']  # its line in notes.jsonl
    tool = runtime_tool(runtime)
    assert 'decision_refs' in tool['parameters']['required']
    prompt = teacher.requests[0]['input'][0]['content']
    assert prompt.count(reference_section('decision-refs')) == 1
    events = [json.loads(line) for line in (Path(config['output']) / 'events.jsonl').read_text().splitlines()]
    refs = [e['payload'] for e in events if e['kind'] == 'decision_refs']
    assert len(refs) == 2 and refs[0]['refs'][0]['host_check'] == 'delivered_this_episode' and refs[1]['refs'] == []
    assert [len(rows) for rows in got] == [4, 4]  # the student chunks executed as without refs


async def test_absent_flag_keeps_tool_prompt_and_packet(config, observation, tmp_path):
    store = tmp_path / "store"
    sha = v2_store(store, [note("classify_objects", "Fingers close early.")])
    from test_flywheel_notes_store import run
    teacher, identity, runtime = await run(config, observation, tmp_path,
        notes_store={"mode": "read_only", "path": str(store), "sha256": sha, "scope": "task"})
    first = FakeTeacher.latest_packet(teacher.requests[0])
    assert 'note_id' not in first['task_notes'][0]
    assert 'decision_refs' not in json.dumps(runtime_tool(runtime))
    assert 'Decision references' not in runtime_prompt(runtime)
    events = (Path(config['output']) / 'events.jsonl').read_text()
    assert '"decision_refs"' not in events
