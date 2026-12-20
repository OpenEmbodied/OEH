"""Review ladder L1: review.judgement is recorded and never executed.

The host removes the object before validation and dispatch; a malformed one is refused like a schema error; the tool and
the prompt change only when it is on. The real-Kernel case runs a review episode end to end with the fake teacher.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from oeh_policy import review_judgement
from oeh_policy.context.action_contract import runtime_tool
from oeh_policy.llm_contract import interaction_contract
from oeh_policy.runtime import Runtime

from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions

GOOD = {'risk_before': 'high', 'error_after': True, 'recoverable': 'no', 'intervene': True,
        'error_type': 'missed_grasp', 'reason': 'the fingers close beside the bowl'}
QUIET = {'risk_before': 'low', 'error_after': False, 'recoverable': 'not_applicable', 'intervene': False,
         'error_type': 'none', 'reason': 'the approach is aligned with the bowl'}


class Recorder(SimpleNamespace):
    def emit(self, kind, payload):
        self.events.append((kind, payload))


def test_extract_strips_and_records():
    runtime = Recorder(events=[], gate=SimpleNamespace(step=64))
    arguments = {'mode': 'student', 'judgement': dict(GOOD)}
    packet = {'request_id': 'r', 'decision': 2, 'observation_id': 'o', 'candidate_id': 'c', 'student_proposal': {'rows': 32}}
    stripped = review_judgement.extract(runtime, arguments, packet, 'call-7')
    assert stripped == {'mode': 'student'} and 'judgement' in arguments  # input not mutated
    [(kind, payload)] = runtime.events
    assert kind == 'review_judgement' and payload['judgement'] == GOOD and payload['call_id'] == 'call-7'
    assert (payload['request_id'], payload['decision'], payload['native_step']) == ('r', 2, 64)
    assert (payload['observation_id'], payload['candidate_id'], payload['candidate_rows']) == ('o', 'c', 32)


@pytest.mark.parametrize('change', [
    {'risk_before': 'huge'}, {'error_after': 'yes'}, {'intervene': 1}, {'recoverable': 'maybe'},
    {'error_type': 'surprise'}, {'reason': ' '}, {'reason': 'x' * 401}, {'extra': 1},
    {'recoverable': 'not_applicable'}, {'error_type': 'none'}])
def test_malformed_is_refused_before_anything_is_recorded(change):
    runtime = Recorder(events=[])
    with pytest.raises(ValueError, match='judgement'):
        review_judgement.extract(runtime, {'judgement': {**GOOD, **change}}, {}, 'c')
    assert runtime.events == []


def test_missing_is_refused():
    with pytest.raises(ValueError, match='judgement is required'):
        review_judgement.extract(Recorder(events=[]), {'mode': 'student'}, {}, 'c')


def test_config_needs_plain_review_and_the_python_channel():
    for cfg, message in (({'mode': 'review', 'review': {'judgement': 1}}, 'boolean'),
                         ({'mode': 'planner', 'review': {'judgement': True}}, 'mode review'),
                         ({'mode': 'review', 'review': {'judgement': True, 'teacher': {'channel': 'brain'}}}, 'python')):
        with pytest.raises(ValueError, match=message):
            review_judgement.validate_config(cfg)
    review_judgement.validate_config({'mode': 'review', 'review': {'judgement': True}})
    review_judgement.validate_config({'mode': 'review', 'review': {}})


def test_shared_contract_strips_the_section():
    assert 'Chunk judgement' not in interaction_contract()


@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')
async def test_recorded_and_motion_unchanged(config, observation, tmp_path):
    def answer(packet, body):
        return {'request_id': packet['request_id'], 'mode': 'student', 'steps': 4, 'reason': 'go', **empty_fields(packet),
                'assessment': assessment(first=packet['decision'] == 0),
                'judgement': GOOD if packet['decision'] == 1 else QUIET}
    teacher = FakeTeacher([answer])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8, judgement=True), ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, 3)
        tool = runtime_tool(runtime)
    finally:
        await runtime.close()
        teacher.close()
    assert [len(rows) for rows in got] == [4, 4, 4]  # a judgement of `intervene: true` executed nothing different
    events = [json.loads(line) for line in Path(config['output'], 'events.jsonl').read_text().splitlines()]
    rows = [e['payload'] for e in events if e['kind'] == 'review_judgement']
    assert [r['judgement'] for r in rows] == [QUIET, GOOD, QUIET]
    assert [r['decision'] for r in rows] == [0, 1, 2]
    assert 'judgement' in tool['parameters']['required']
    assert 'Chunk judgement' in teacher.requests[0]['input'][0]['content']
