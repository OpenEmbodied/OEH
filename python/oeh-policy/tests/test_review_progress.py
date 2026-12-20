"""Review ladder L3: the progress judgement after a rescue cell. The service is real over a real socket; only its `locate` is a
stub here (real SAM3 runs on the node: experiments/review-ladder/L3)."""
import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np
import pytest

from oeh_policy import review_progress
from oeh_policy.llm_contract import interaction_contract
from oeh_policy.perception import review_locate
from oeh_policy.runtime import Runtime

from test_review_judgement import GOOD
from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions
from test_review_rescue_cell import GUARD, KERNEL, STEP_RIGHT, events_of, payloads, seen_packets, student

WATCH = {'object': 'the white bowl', 'expect': 'moved', 'target': None, 'arm': None}
LOCATING = """
def rescue(api):
    seen = api.locate('the white bowl', 'cam_head')
    s = api.state()
    p = s['eef']['right']
    x, y, z = p['position']
    api.eef_target('right', {'position': [x, y, z + 0.01], 'quaternion_wxyz': p['quaternion_wxyz']})
    return {'found': seen['found']}
"""


def seen(xyz, rc=None, area=1000):
    rc = rc if rc is not None else [100 + int(xyz[0] * 1000), 100]
    return {'found': True, 'center_xyz': xyz, 'centroid_rc': rc, 'area_px': area}


EEF = {'left': {'position': [0, 0, .2], 'opening': .5, 'previous_opening': .51, 'gripper_command': .4},
       'right': {'position': [0, 0, .2], 'opening': .01, 'previous_opening': .01, 'gripper_command': .4}}
REACH = .13
MOVED, LIFTED = {**WATCH, 'expect': 'moved'}, {**WATCH, 'expect': 'lifted'}
TOWARD, HELD = {**WATCH, 'expect': 'toward', 'target': [.1, 0]}, {**WATCH, 'expect': 'held', 'arm': 'left'}


@pytest.mark.parametrize('watch, pre, post, verdict', [
    (MOVED, seen([0, 0, .1]), seen([.03, 0, .1]), 'advanced'),
    (MOVED, seen([0, 0, .1]), seen([.005, 0, .1]), 'not_advanced'),
    (MOVED, seen([0, 0, .1], [100, 100]), seen([.03, 0, .1], [103, 100]), 'not_advanced'),  # 3D jumps, the mask stays
    (MOVED, seen([0, 0, .1]), seen([.03, 0, .1], area=1400), 'unknown'),  # another view of it
    (MOVED, seen([0, 0, .1]), seen([.3, 0, .1]), 'unknown'),  # the other bowl
    (MOVED, {'found': False}, seen([.03, 0, .1]), 'unknown'),
    (MOVED, seen([0, 0, .1]), {'found': True, 'geometry_error': 'flat'}, 'unknown'),
    (MOVED, seen([0, 0, .1]), {'error': 'OSError: gone'}, 'unknown'),
    (LIFTED, seen([0, 0, .1], [100, 100]), seen([0, 0, .13], [90, 100]), 'advanced'),
    (LIFTED, seen([0, 0, .1]), seen([.05, 0, .1]), 'not_advanced'),
    (TOWARD, seen([0, 0, .1]), seen([.03, 0, .1]), 'advanced'),
    (TOWARD, seen([0, 0, .1], [100, 100]), seen([-.03, 0, .1], [130, 100]), 'not_advanced'),
    (HELD, {'found': False}, {'found': False}, 'advanced'),  # the opening decides; the words are evidence
    (HELD, seen([0, 0, .1]), seen([.5, 0, .1]), 'advanced'),
    ({**HELD, 'arm': 'right'}, seen([0, 0, .1]), {'found': False}, 'not_advanced'),  # shut on nothing
])
def test_judge(watch, pre, post, verdict):
    assert review_progress.judge(watch, pre, post, EEF, REACH)['verdict'] == verdict


def test_a_malformed_answer_is_not_the_episodes_problem():
    assert review_progress.judge(MOVED, {'found': True, 'center_xyz': [0, 0, .1]}, seen([0, 0, .1]), EEF, REACH)[
        'verdict'] == 'unknown'


def test_an_open_gripper_holds_nothing():
    eef = {**EEF, 'left': {**EEF['left'], 'gripper_command': 1.}}
    assert review_progress.judge(HELD, seen([0, 0, .1]), seen([0, 0, .1]), eef, REACH)['verdict'] == 'not_advanced'


def test_a_gripper_still_closing_is_not_held():
    eef = {**EEF, 'left': {**EEF['left'], 'opening': .4, 'previous_opening': .5}}
    assert review_progress.judge(HELD, seen([0, 0, .1]), seen([0, 0, .1]), eef, REACH)['verdict'] == 'unknown'


@pytest.mark.parametrize('change, message', [
    ({'expect': 'toward'}, 'needs target'),
    ({'target': [1, 2]}, 'null unless expect is toward'),
    ({'expect': 'held'}, 'needs arm'),
    ({'arm': 'left'}, 'null unless expect is held'),
    ({'expect': 'fixed'}, 'must be one of'),
    ({'camera': 'cam_head'}, 'takes object'),
    ({'object': ''}, '1..200'),
])
def test_watch_is_refused_input(change, message):
    with pytest.raises(ValueError, match=message):
        review_progress.check_watch({**WATCH, **change}, ('left', 'right'))


def test_config_needs_the_cell():
    with pytest.raises(ValueError, match='needs review.rescue_cell'):
        review_progress.validate_config({'review': {'rescue_progress': {'socket': 's'}}})
    with pytest.raises(ValueError, match='exactly'):
        review_progress.validate_config({'review': {'rescue_cell': True, 'rescue_progress': {'socket': 's', 'gpu': 1}}})


def test_shared_contract_strips_the_section():
    assert 'Progress after a rescue' not in interaction_contract()


class Located:
    """The service on a real socket, with a stub `locate`: each call one step further along x."""

    def __init__(self, fail=False):
        self.directory = tempfile.mkdtemp(dir='/tmp')
        self.path = os.path.join(self.directory, 's.sock')
        self.calls, self.fail = [], fail

    def measure(self, primitives, text, camera='cam_head', min_score=.2):
        if self.fail:
            raise RuntimeError('out of memory')
        observation = primitives.env.get_obs()
        assert set(observation['vision']) == {'cam_head', 'cam_left_wrist', 'cam_right_wrist'}
        assert set(observation['vision']['cam_head']) == {'color'}  # nothing but colour reaches it
        assert primitives.colour_only is True
        self.calls.append((text, camera, min_score))
        return {'found': True, 'score': .9, 'center_xyz': [.03 * len(self.calls), 0., .1],
                'centroid_rc': [100 + 30 * len(self.calls), 100], 'area_px': 1000}

    def __enter__(self):
        self.service = review_locate.Service(self.path, object(), self.measure)
        threading.Thread(target=self.service.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.service.shutdown()
        self.service.server_close()


def test_the_service_answers_and_survives_a_failure(observation):
    payload = review_locate.pack(observation)
    params = {'text_prompt': 'the bowl', 'camera': 'cam_head', 'min_score': .2}
    with Located() as service:
        first = review_locate.locate(service.path, params, payload)
        assert first['found'] is True and first['center_xyz'] == [.03, 0., .1]
        assert first['protocol'] == 'oeh.planner-python-cell.locate.v1'
        service.fail = True
        with pytest.raises(RuntimeError, match='out of memory'):
            review_locate.locate(service.path, params, payload)
        service.fail = False
        assert review_locate.locate(service.path, params, payload)['center_xyz'] == [.06, 0., .1]


def test_a_missing_service_raises(observation):
    with pytest.raises(OSError):
        review_locate.locate('/tmp/no-such-locate.sock', {'text_prompt': 'x', 'camera': 'cam_head', 'min_score': .2},
                             review_locate.pack(observation))


def answer_with(code, watch):
    def answer(packet, body):
        if packet['decision'] != 1:
            return student(packet)
        return {'request_id': packet['request_id'], 'mode': 'rescue', 'steps': 4, 'reason': 'the fingers miss the bowl',
                'rescue': {'code': code, 'watch': watch}, **empty_fields(packet), 'judgement': GOOD,
                'assessment': assessment(status='failed', intent='misaligned', first=not packet['task_started'])}
    return answer


async def run(config, observation, tmp_path, script, path, calls=5):
    teacher = FakeTeacher(script)
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=30, judgement=True, rescue_cell=True,
                                    guard=GUARD, rescue_progress={'socket': path}), ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, calls)
    finally:
        await runtime.close()
        teacher.close()
    return got, events_of(config), teacher


@KERNEL
async def test_the_next_packet_has_the_judgement(config, observation, tmp_path):
    with Located() as service:
        got, events, teacher = await run(config, observation, tmp_path, [answer_with(STEP_RIGHT, WATCH)], service.path)
    assert [len(rows) for rows in got] == [4, 1, 1, 4, 4]
    [judged] = payloads(events, 'rescue_progress')
    assert judged['verdict'] == 'advanced' and judged['displacement_m'][0] == pytest.approx(.03)
    assert judged['pre_step'] < judged['post_step'] and judged['pre_observation_id'] != judged['post_observation_id']
    assert service.calls == [('the white bowl', 'cam_head', .2)] * 2
    packets = seen_packets(teacher)
    assert [p['decision'] for p in packets] == [0, 1, 3, 4]
    progress = packets[2]['rescue_cell']['last_result']['progress']
    assert progress['verdict'] == 'advanced' and progress['physical_effect_verified'] is False
    assert 'last_result' not in packets[3]['rescue_cell']
    body = teacher.requests[0]
    assert 'Progress after a rescue' in body['input'][0]['content'] and '"watch"' in json.dumps(body['tools'])
    stored = json.loads((Path(config['output']) / 'teacher' / 'rescue' / 'rescue-0001' / 'progress.json').read_text())
    assert stored['verdict'] == 'advanced' and stored['eef']['right']['opening'] is not None
    assert stored['mask_shift_px'] == 30 and stored['eef']['right']['previous_opening'] is not None


@KERNEL
async def test_api_locate_moves_nothing(config, observation, tmp_path):
    with Located() as service:
        got, events, _ = await run(config, observation, tmp_path, [answer_with(LOCATING, WATCH)], service.path, 4)
    primitives = payloads(events, 'rescue_cell_primitive')
    assert [(p['method'], p['status'], p['executed_rows']) for p in primitives] == [
        ('locate', 'measured', 0), ('eef_target', 'executed', 1)]
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed' and result['value'] == {'found': True} and result['acknowledged_rows'] == 1


@KERNEL
@pytest.mark.parametrize('fail', [True, False])
async def test_a_failed_measurement_is_unknown_and_the_episode_goes_on(config, observation, tmp_path, fail):
    if fail:
        with Located(fail=True) as service:
            got, events, teacher = await run(config, observation, tmp_path, [answer_with(STEP_RIGHT, WATCH)], service.path)
    else:
        got, events, teacher = await run(config, observation, tmp_path, [answer_with(STEP_RIGHT, WATCH)], '/tmp/no-locate.sock')
    assert [len(rows) for rows in got] == [4, 1, 1, 4, 4]  # exactly the rows of the same cell with a working service
    [judged] = payloads(events, 'rescue_progress')
    assert judged['verdict'] == 'unknown' and 'error' in judged['pre'] and 'error' in judged['post']
    assert seen_packets(teacher)[2]['rescue_cell']['last_result']['progress']['verdict'] == 'unknown'


@KERNEL
async def test_a_failed_locate_raises_in_the_cell_and_it_goes_on(config, observation, tmp_path):
    code = """
def rescue(api):
    try:
        api.locate('the white bowl')
    except RuntimeError:
        api.hold(1)
        return 'held'
    return 'seen'
"""
    got, events, _ = await run(config, observation, tmp_path, [answer_with(code, WATCH)], '/tmp/no-locate.sock', 4)
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed' and result['value'] == 'held'
    assert [p['status'] for p in payloads(events, 'rescue_cell_primitive')] == ['refused', 'executed']


@KERNEL
async def test_a_cell_that_moved_nothing_is_not_judged(config, observation, tmp_path):
    with Located() as service:
        _, events, _ = await run(config, observation, tmp_path, [answer_with('def rescue(api):\n    return 1', WATCH)],
                                 service.path, 3)
    assert not payloads(events, 'rescue_progress')


@KERNEL
async def test_a_rescue_without_watch_is_corrected(config, observation, tmp_path):
    bare = answer_with(STEP_RIGHT, WATCH)

    def answer(packet, body):
        result = bare(packet, body)
        if packet['decision'] == 1 and 'needs rescue' not in json.dumps(body['input']):
            result['rescue'] = {'code': STEP_RIGHT}
        return result
    with Located() as service:
        _, events, teacher = await run(config, observation, tmp_path, [answer], service.path, 3)
    assert len(payloads(events, 'rescue_cell_authorized')) == 1
    assert any('needs rescue' in json.dumps(body['input']) for body in teacher.requests)


@KERNEL
async def test_off_is_exactly_the_cell_of_l2(config, observation, tmp_path):
    from test_review_rescue_cell import run as run_l2, cell_script
    got, events, teacher = await run_l2(config, observation, tmp_path, cell_script(STEP_RIGHT), 3)
    body = teacher.requests[0]
    assert 'Progress after a rescue' not in body['input'][0]['content'] and 'watch' not in json.dumps(body['tools'])
    assert not payloads(events, 'rescue_progress')
    assert not (Path(config['output']) / 'teacher' / 'rescue' / 'rescue-0001' / 'progress.json').exists()
