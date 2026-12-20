"""Review ladder L2: the rescue cell bound to the review decision packet.

The three properties are proved on the real Kernel with the fake teacher: unknown delivery is not replayed, only rows with
matching receipts count, and the envelope does not renew. The rest pins the hand-back to OpenWAM and the OFF path.
"""
import json
import os
from pathlib import Path

import pytest

from oeh_policy import review_rescue_cell as rescue_cell
from oeh_policy.llm_contract import interaction_contract
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import TeacherBrain

from test_review_judgement import GOOD, QUIET
from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions

GUARD = {'enforce': True, 'hold_grip': True, 'grip_note': True, 'even_eef': True}
KERNEL = pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')

STEP_RIGHT = """
def rescue(api):
    s = api.state()
    p = s['eef']['right']
    x, y, z = p['position']
    r = api.eef_target('right', {'position': [x, y, z + 0.01], 'quaternion_wxyz': p['quaternion_wxyz']})
    q = r['state']['eef']['right']
    assert 0 <= q['gripper_opening'] <= 1 and p['gripper_opening'] >= 0
    x, y, z = q['position']
    api.eef_target('right', {'position': [x, y, z + 0.01], 'quaternion_wxyz': q['quaternion_wxyz']})
    return {'rows': 2}
"""


def student(packet, steps=4, judgement=QUIET):
    return {'request_id': packet['request_id'], 'mode': 'student', 'steps': steps, 'reason': 'go', 'rescue': None,
            **empty_fields(packet), 'assessment': assessment(first=not packet['task_started']),
            'judgement': judgement}


def rescue(packet, code, steps=4):
    return {'request_id': packet['request_id'], 'mode': 'rescue', 'steps': steps, 'reason': 'the fingers miss the bowl',
            'rescue': {'code': code}, **empty_fields(packet), 'judgement': GOOD,
            'assessment': assessment(status='failed', intent='misaligned', first=not packet['task_started'])}


def cell_script(code, steps=4):
    """Student on the first decision, a cell on the second, student after."""
    def answer(packet, body):
        return rescue(packet, code, steps) if packet['decision'] == 1 else student(packet)
    return [answer]


def events_of(config):
    return [json.loads(line) for line in Path(config['output'], 'events.jsonl').read_text().splitlines()]


def payloads(events, kind):
    return [e['payload'] for e in events if e['kind'] == kind]


def seen_packets(teacher):
    return [teacher.latest_packet(body) for body in teacher.requests]


async def run(config, observation, tmp_path, script, calls, **review):
    teacher = FakeTeacher(script)
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=30, judgement=True, rescue_cell=True,
                                    guard=GUARD, **review), ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, calls)
    finally:
        await runtime.close()
        teacher.close()
    return got, events_of(config), teacher


# -- without a kernel --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('code, message', [
    ('import os\ndef rescue(api):\n    return 1', 'unsupported cell syntax'),
    ('def rescue(api):\n    return open', None),  # no builtin to reach: refused at run time, not here
    ('def helper(api):\n    return 1', 'exactly one def rescue'),
    ('def rescue(api, more):\n    return 1', 'exactly one def rescue'),
    ('def rescue(*api):\n    return 1', 'exactly one def rescue'),
    ('def rescue(api):\n    return robot.state()', 'uses api'),
    ('def rescue(api):\n    return api._call', 'private'),
    ('def rescue(api):\n    return api.__class__', 'private'),
    ('def rescue(api):\n    return api.skill()', 'unsupported cell attribute'),
    ('def rescue(api):\n    return api.locate("x")', 'unsupported cell attribute'),
    ('rescue_now = 1\nprint(rescue_now)\ndef rescue(api):\n    return 1', 'top level'),
    ('def rescue(api:\n', 'does not parse'),
    ('', 'bounded nonempty'),
])
def test_source_is_refused_before_authorization(code, message):
    if message is None:
        rescue_cell.check_source(code)
        return
    with pytest.raises(ValueError, match=message):
        rescue_cell.check_source(code)


def test_config_needs_judgement_every_chunk_and_a_kept_grip():
    good = {'mode': 'review', 'review': {'rescue_cell': True, 'judgement': True, 'guard': GUARD}}
    rescue_cell.validate_config(good)
    rescue_cell.validate_config({'mode': 'review', 'review': {}})
    for change, message in (
            ({'mode': 'planner'}, 'mode review'),
            ({'review': {**good['review'], 'rescue_cell': 1}}, 'boolean'),
            ({'review': {**good['review'], 'judgement': False}}, 'judgement'),
            ({'review': {**good['review'], 'rescue_cell_rows': 33}}, '1..32'),
            ({'review': {**good['review'], 'rescue_cell_rows': True}}, '1..32'),
            ({'review': {**good['review'], 'guard': {'enforce': True}}}, 'hold_grip'),
            ({'review': {**good['review'], 'schedule': 'on_stall'}}, 'every_chunk'),
            ({'review': {**good['review'], 'teacher': {'channel': 'brain'}}}, 'python'),
            ({'review': {**good['review'], 'teacher': {'input_context': {}, 'x': 1}}}, None),
            ({'review': {**good['review'], 'teacher': {'input_context': {'profile': 'bounded-v1'}}}}, 'projection'),
            ({'review': {'rescue_cell_rows': 8}}, 'needs review.rescue_cell')):
        if message is None:
            continue
        with pytest.raises(ValueError, match=message):
            rescue_cell.validate_config({**good, **change})


def test_shared_contract_strips_the_section():
    assert 'Rescue cell' not in interaction_contract()


# -- on the real Kernel ------------------------------------------------------------------------------------------------

@KERNEL
async def test_rescue_runs_with_receipts_and_hands_back(config, observation, tmp_path):
    got, events, teacher = await run(config, observation, tmp_path, cell_script(STEP_RIGHT), 5)
    assert [len(rows) for rows in got] == [4, 1, 1, 4, 4]
    [authorized] = payloads(events, 'rescue_cell_authorized')
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed' and result['value'] == {'rows': 2} and result['acknowledged_rows'] == 2
    assert authorized['source'] == STEP_RIGHT and authorized['row_budget'] == 4
    assert authorized['request_id'] and authorized['candidate_sha256'] and authorized['configuration_sha256']
    primitives = payloads(events, 'rescue_cell_primitive')
    assert [p['status'] for p in primitives] == ['executed', 'executed']
    # Intermediate packets never reach the model: decisions 0 (student), 1 (the cell), then the hand-back and the next.
    seen = seen_packets(teacher)
    assert [p['decision'] for p in seen] == [0, 1, 3, 4]
    handback = seen[2]['rescue_cell']
    assert handback['available'] is False and handback['last_result']['status'] == 'completed'
    assert handback['last_result']['acknowledged_rows'] == 2
    assert seen[3]['rescue_cell']['available'] is True  # OpenWAM ran, so a cell is available again
    assert 'last_result' not in seen[3]['rescue_cell']
    # OpenWAM goes on after the hand-back: a fresh candidate, a different one from the origin's.
    assert seen[2]['candidate_id'] != seen[1]['candidate_id']
    root = Path(config['output']) / 'teacher' / 'rescue' / 'rescue-0001'
    assert (root / 'source.py').read_text() == STEP_RIGHT
    assert json.loads((root / 'result.json').read_text())['status'] == 'completed'
    assert len(json.loads((root / 'primitives.json').read_text())) == 2
    # Every cell row has a matching authorization, receipt and execution.
    tickets = payloads(events, 'native_action_authorized')
    receipts = {r['trace_id']: r for r in payloads(events, 'oeh_receipt')}
    for ticket in tickets:
        assert receipts[ticket['trace_id']]['executed_action_sha256'] == ticket['action_sha256']


@KERNEL
async def test_the_envelope_does_not_renew(config, observation, tmp_path):
    # Each target is within 5 cm of where the arm is, but the third leaves 5 cm from where the cell started.
    code = """
def rescue(api):
    s = api.state()
    start = s['initial_eef']['right']
    x, y, z = start['position']
    q = start['quaternion_wxyz']
    api.eef_target('right', {'position': [x, y, z + 0.02], 'quaternion_wxyz': q})
    api.eef_target('right', {'position': [x, y, z + 0.04], 'quaternion_wxyz': q})
    try:
        api.eef_target('right', {'position': [x, y, z + 0.06], 'quaternion_wxyz': q})
    except RuntimeError:
        return 'refused'
    return 'moved'
"""
    got, events, teacher = await run(config, observation, tmp_path, cell_script(code), 4)
    assert [len(rows) for rows in got] == [4, 1, 1, 4]
    [result] = payloads(events, 'rescue_cell_result')
    assert result['value'] == 'refused' and result['acknowledged_rows'] == 2
    refused = [p for p in payloads(events, 'rescue_cell_primitive') if p['status'] == 'refused']
    assert len(refused) == 1 and refused[0]['executed_rows'] == 0 and 'does not renew' in refused[0]['reason']


@KERNEL
async def test_the_row_budget_only_counts_down(config, observation, tmp_path):
    got, events, _ = await run(config, observation, tmp_path, cell_script("""
def rescue(api):
    done = 0
    while True:
        try:
            done += api.hold(1)['executed_rows']
        except RuntimeError:
            return done
""", steps=1), 3)
    assert [len(rows) for rows in got] == [4, 1, 4]
    [result] = payloads(events, 'rescue_cell_result')
    assert result['value'] == 1 and result['acknowledged_rows'] == 1


@KERNEL
async def test_unknown_delivery_is_not_replayed_and_the_old_chunk_does_not_run(config, observation, tmp_path, monkeypatch):
    original = TeacherBrain._propose
    proposals = []

    async def failing(self, ctx, packet, decision, assessment):
        proposals.append(packet['request_id'])
        if str(decision['reason']).startswith('Rescue cell') and len(proposals) == 3:
            raise RuntimeError('lost the proposal')  # the second primitive: whether it was delivered is not known
        return await original(self, ctx, packet, decision, assessment)

    monkeypatch.setattr(TeacherBrain, '_propose', failing)
    got, events, teacher = await run(config, observation, tmp_path, cell_script(STEP_RIGHT), 5)
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'unknown' and result['acknowledged_rows'] == 1
    assert [p['status'] for p in payloads(events, 'rescue_cell_primitive')] == ['executed', 'unknown']
    # Student, the first row, then a hold instead of the packet's chunk: nothing replays, the worker is gone.
    assert [len(rows) for rows in got][:3] == [4, 1, 1]
    assert [e['reason'] for e in payloads(events, 'review_packet_abandoned')
            if e.get('cause') == 'rescue_delivery_unknown']
    fallback = [e for e in payloads(events, 'review_harness_action') if e['kind'] == 'fallback']
    assert fallback == []
    seen = seen_packets(teacher)
    after = next(p for p in seen if 'last_result' in p['rescue_cell'])
    assert after['rescue_cell']['last_result']['status'] == 'unknown'
    assert after['candidate_id'] not in {p['candidate_id'] for p in seen if p is not after}
    # The model never saw the packet of the unknown primitive; its chunk was held, not run.
    packets = payloads(events, 'teacher_packet')
    abandoned = {e['request_id'] for e in payloads(events, 'review_packet_abandoned')}
    assert abandoned and abandoned.isdisjoint(p['request_id'] for p in seen)
    assert abandoned < {p['request_id'] for p in packets}
    assert len(payloads(events, 'rescue_cell_authorized')) == 1


@KERNEL
async def test_a_cell_that_moved_nothing_is_not_retried_in_the_same_decision(config, observation, tmp_path):
    code = 'def rescue(api):\n    return api.state()["remaining_rows"]\n'

    def answer(packet, body):
        if packet['decision'] == 1 and packet['rescue_cell']['available'] and not answer.done:
            answer.done = True
            return rescue(packet, code)
        if packet['decision'] == 1 and not answer.again:
            answer.again = True  # a second cell for the same packet
            return rescue(packet, code)
        return student(packet)
    answer.done = answer.again = False
    got, events, teacher = await run(config, observation, tmp_path, [answer], 3)
    assert [len(rows) for rows in got] == [4, 4, 4]
    assert len(payloads(events, 'rescue_cell_authorized')) == 1
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed' and result['value'] == 4 and result['acknowledged_rows'] == 0
    invalid = payloads(events, 'teacher_invalid')
    assert any('no rescue cell is available' in row['error'] for row in invalid)


@pytest.mark.parametrize('code, status', [
    ('def rescue(api):\n    raise ValueError("no")\n', 'error'),
    ('def rescue(api):\n    while True:\n        pass\n', 'error'),  # the line budget
    ('def rescue(api):\n    return sum(range(10 ** 12))\n', 'error'),  # the CPU rlimit kills the worker
    ('def rescue(api):\n    return [0] * (10 ** 11)\n', 'error'),  # the address-space rlimit
])
@KERNEL
async def test_a_failing_cell_ends_and_hands_back(config, observation, tmp_path, code, status):
    got, events, teacher = await run(config, observation, tmp_path, cell_script(code), 3)
    assert [len(rows) for rows in got] == [4, 4, 4]
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == status and result['acknowledged_rows'] == 0


@KERNEL
async def test_after_a_rescue_a_teacher_failure_runs_the_fresh_chunk(config, observation, tmp_path):
    def answer(packet, body):
        if packet['decision'] == 1:
            return rescue(packet, STEP_RIGHT)
        if 'last_result' in packet['rescue_cell']:
            return {'mode': 'nonsense'}  # refused until the teacher gives up on this packet
        return student(packet)
    got, events, _ = await run(config, observation, tmp_path, [answer], 4)
    assert [len(rows) for rows in got] == [4, 1, 1, 4]
    [fallback] = [e for e in payloads(events, 'review_harness_action') if e['kind'] == 'fallback']
    packets = payloads(events, 'teacher_packet')
    assert fallback['request_id'] == packets[3]['request_id']  # the packet on the latest observation, not the origin's


@KERNEL
async def test_intervene_and_mode_rescue_go_together(config, observation, tmp_path):
    def answer(packet, body):
        if packet['decision'] == 1 and not answer.first:
            answer.first = True
            return student(packet, judgement=GOOD)  # intervene true, with a cell available
        if packet['decision'] == 1 and not answer.second:
            answer.second = True
            return {**rescue(packet, STEP_RIGHT), 'judgement': QUIET}  # a cell without intervene
        return student(packet)
    answer.first = answer.second = False
    got, events, _ = await run(config, observation, tmp_path, [answer], 3)
    assert [len(rows) for rows in got] == [4, 4, 4]
    assert payloads(events, 'rescue_cell_authorized') == []
    invalid = [row['error'] for row in payloads(events, 'teacher_invalid')]
    assert any('answered with mode rescue' in error for error in invalid)
    assert any('mode rescue needs judgement.intervene true' in error for error in invalid)


@KERNEL
async def test_off_has_no_field_no_tool_change_and_no_prompt(config, observation, tmp_path):
    def answer(packet, body):
        return {'request_id': packet['request_id'], 'mode': 'student', 'steps': 4, 'reason': 'go', **empty_fields(packet),
                'assessment': assessment(first=packet['decision'] == 0), 'judgement': QUIET}
    teacher = FakeTeacher([answer])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8, judgement=True), ChunkBackend())
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 2)
    finally:
        await runtime.close()
        teacher.close()
    body = teacher.requests[0]
    assert 'Rescue cell' not in body['input'][0]['content']
    assert 'rescue' not in json.dumps(body['tools'])
    assert 'rescue_cell' not in teacher.latest_packet(body)
    assert not (Path(config['output']) / 'teacher' / 'rescue').exists()
    assert not any(e['kind'].startswith('rescue_cell') for e in events_of(config))


def test_the_cell_reads_a_grip_with_the_skills_threshold_not_the_guards():
    from oeh_policy import rescue_skills, review_guard, review_rescue_cell
    assert review_rescue_cell.HOLD_MAX == rescue_skills.HOLD_MAX == 0.75 and review_guard.HOLD_MAX == 0.6
    packet = {"current_eef": {"left": {"gripper_command": 0.672}, "right": {"gripper_command": 0.8}}}
    keep = review_rescue_cell.RescueCell._keep
    assert keep(None, packet, "left") is True and keep(None, packet, "right") is False
