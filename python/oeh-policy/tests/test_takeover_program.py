"""Review ladder L3: the takeover program (oeh_policy.takeover_program) around a skills rescue cell."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from oeh_policy import takeover_program
from oeh_policy.contracts import digest, validate_review
from oeh_policy.runtime import Runtime

from test_review_replay import REFERENCE, REFERENCE_DIGEST
from test_review_mode import ChunkBackend, FakeTeacher, review_config
from test_review_rescue_cell import GUARD, STEP_RIGHT, events_of, payloads, rescue, student
from test_rescue_auto import run_with_truth, truth_from_state
from test_rescue_skills import SKILLS_ON, TRUTH

KERNEL = pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')
SKILLS_MODEL = {**SKILLS_ON, 'truth_in_cell': True, 'model_cells': True}
BASE = {'rescue_cell': True, 'rescue_cell_rows': 400, 'judgement': True, 'guard': {**GUARD, 'release_check': 2},
        'sim_truth': TRUTH, 'rescue_skills': SKILLS_MODEL}
VALID = {**REFERENCE, **BASE}


def test_without_the_key_the_review_block_and_its_hash_are_unchanged():
    assert digest(validate_review(copy.deepcopy(REFERENCE))) == REFERENCE_DIGEST
    assert 'takeover_program' not in validate_review(copy.deepcopy(VALID))


def test_validate_takeover_program_and_its_needs():
    out = validate_review({**VALID, 'takeover_program': {}})['takeover_program']
    assert out == {'budget_steps': 300, 'max_programs': 3, 'cooldown': 3, 'no_progress_steps': 0, 'recipe_only': False, 'hold_after_lock': False,
                   'advisory': False, 'lock_mode': 'enforce', 'hold_after_program': False,
                   'triggers': {'truth': ['truth_carry_slip', 'truth_release_check'], 'start': False, 'model': True},
                   'recipes': {}}
    with pytest.raises(ValueError, match='hold_after_program must be boolean'):
        validate_review({**VALID, 'takeover_program': {'hold_after_program': 1}})
    rec = validate_review({**VALID, 'takeover_program': {'recipes': {'the box': 'pack it', 'T-shaped': {'text': 'push it', 'start': True}}}})
    assert rec['takeover_program']['recipes'] == {'the box': {'text': 'pack it', 'start': False, 'model': True}, 'T-shaped': {'text': 'push it', 'start': True, 'model': True}}
    with pytest.raises(ValueError, match='recipe_only must be boolean'):
        validate_review({**VALID, 'takeover_program': {'recipe_only': 1}})
    for review, message in (
            ({**VALID, 'rescue_skills': SKILLS_ON, 'takeover_program': {}}, 'model_cells and truth_in_cell'),
            ({**VALID, 'rescue_cell_rows': 200, 'takeover_program': {}}, 'must not exceed review.rescue_cell_rows'),
            ({**VALID, 'takeover_program': {}, 'rescue_auto': {}}, 'exclude each other'),
            ({**VALID, 'takeover_program': {'triggers': {'truth': ['no_such']}}}, 'triggers.truth is a list'),
            ({**VALID, 'takeover_program': {'triggers': {'start': 1}}}, 'triggers.start must be boolean'),
            ({**VALID, 'takeover_program': {'recipes': {'': 'x'}}}, 'recipes maps'),
            ({**VALID, 'takeover_program': {'recipes': {'a': {'text': 'x', 'start': 1}}}}, 'recipes maps'),
            ({**VALID, 'takeover_program': {'budget_steps': 0}}, 'budget_steps must be 1..400'),
            ({**VALID, 'takeover_program': {'bogus': 1}}, 'takes'),
            ({**VALID, 'takeover_program': {'budget_steps': 1040}}, 'budget_steps must be 1..400'),
            ({**VALID, 'takeover_program': {'max_cell_rows': 399}}, 'max_cell_rows must be 400..'),
            ({**VALID, 'takeover_program': {'max_cell_rows': 1040.0}}, 'max_cell_rows must be 400..')):
        with pytest.raises(ValueError, match=message):
            validate_review(copy.deepcopy(review))


def test_max_cell_rows_lets_one_program_run_past_400_rows_and_its_absence_keeps_the_cap():
    long = validate_review({**VALID, 'rescue_cell_rows': 1040, 'takeover_program': {'max_cell_rows': 1040, 'budget_steps': 1040}})
    assert long['takeover_program']['max_cell_rows'] == 1040 and long['takeover_program']['budget_steps'] == 1040
    assert 'max_cell_rows' not in validate_review({**VALID, 'takeover_program': {}})['takeover_program']  # absent: block unchanged
    from oeh_policy import rescue_skills
    assert rescue_skills.cell_row_limit({'review': long}, 4)[1] == 1040  # review.rescue_cell_rows may be 1040 at this level
    assert rescue_skills.cell_row_limit({'review': {**VALID, 'takeover_program': {}}}, 4)[1] == 400  # and only 400 without it
    from oeh_policy import review_rescue_cell

    def program(cfg, limit, step=100):
        class Runtime:
            gate = type('gate', (), {'step': step})
        Runtime.cfg = {'native_step_limit': limit}
        tp = takeover_program.TakeoverProgram.__new__(takeover_program.TakeoverProgram)
        tp.runtime, tp.cfg, tp.locked, tp.programs = Runtime(), cfg, {}, []
        # the rows one cell may run: the takeover budget, then the rescue cell's own cap (review_rescue_cell: min(max_rows, rest))
        return min(tp.budget_now(), review_rescue_cell.max_rows({'review': {'rescue_cell_rows': cfg['_rows']}}))
    assert program({**long['takeover_program'], '_rows': long['rescue_cell_rows']}, 1300) == 1040  # past 400 in one program
    short = validate_review({**VALID, 'takeover_program': {'budget_steps': 400}})
    assert program({**short['takeover_program'], '_rows': short['rescue_cell_rows']}, 1300) == 400  # unset: cut at 400 as before


def test_the_gain_is_the_simulators_own():
    before = takeover_program._progress({'objects': {'car': {'qualifies': False}, 'box': {}}, 'stage_count': 1, 'success': True,
                                         'success_checks': [False, True]})
    assert before == {'success': False, 'stage_count': 1, 'qualified': []}  # env.success is not task success
    assert takeover_program._progress({'success_checks': [True, True]})['success'] is True
    now = takeover_program._progress({'objects': {'car': {'qualifies': True}}, 'stage_count': 1, 'success': False})
    assert takeover_program._gained(before, now) == {'success': False, 'stages_gained': 0, 'newly_qualified': ['car'], 'done': True}
    assert takeover_program._gained(before, before)['done'] is False


def truth_with_scene(dropped_after):
    base = truth_from_state(dropped_after)

    def truth_of(step, state):
        truth = base(step, state)
        truth['scene'] = {'rest': {'car': {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}}, 'box': None}
        if step >= 30:
            truth['objects']['car']['qualifies'] = True
        return truth
    return truth_of


@KERNEL
async def test_the_first_packet_requires_the_program_and_its_budget_caps_the_rows(config, observation, tmp_path):
    observation['state']['right_ee_joint_state'] = np.array([.5], np.float32)
    asked = []

    def answer(packet, body):
        view = packet.get('takeover') or {}
        if view.get('required') and not asked:
            asked.append('declined')
            return student(packet)  # refused: required
        if view.get('required') and len(asked) == 1:
            asked.append('over_budget')
            return rescue(packet, STEP_RIGHT, steps=view['budget_steps'] + 1)  # refused: over the budget
        if view.get('required'):
            asked.append('program')
            return rescue(packet, STEP_RIGHT, steps=view['budget_steps'])
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **BASE)
    cfgd['review']['takeover_program'] = {'budget_steps': 12, 'max_programs': 2,
                                          'triggers': {'truth': [], 'start': True, 'model': False},
                                          'recipes': {'the box': 'put every object in the box, front side left'}}
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        runtime.method.gripper_commands['right'] = 0.5
        await run_with_truth(runtime, observation, 24, truth_with_scene(dropped_after=5))
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    views = payloads(events, 'takeover_view')
    first = next(v for v in views if v['required'])
    assert first['origin'] == 'start' and first['budget_steps'] == 12 and first['decision'] >= 1  # after the first truth read
    assert not views[0]['required'] and not views[0]['available']  # the truthless first packet offers nothing
    invalid = [row['error'] for row in payloads(events, 'teacher_invalid')]
    assert any('takeover.required is set (start)' in e for e in invalid), invalid
    assert any('at most takeover.budget_steps' in e for e in invalid), invalid
    [program] = payloads(events, 'takeover_program')
    assert program['origin'] == 'start' and program['budget'] == 12
    [result] = payloads(events, 'takeover_result')
    assert result['status'] == 'completed' and result['rows'] == 2 and result['why'] in ('returned', 'subgoal_done')
    # after the program: the model is not required again (start fired once) and model triggers are off
    later = [v for v in views if v['decision'] > program['started_decision']]
    assert later and not any(v['required'] or v['available'] for v in later)
    seen = [teacher.latest_packet(body) for body in teacher.requests]
    shown = next(p for p in seen if p.get('takeover', {}).get('required'))
    assert shown['takeover']['recipe']['matched'] == 'the box' if shown['takeover']['recipe'] else True
    assert 'instructions' in shown['takeover'] and shown['takeover']['truth']['tcp']['right']
    identity = json.loads(Path(cfgd['output'], 'identity.json').read_text())
    assert identity['review']['takeover_program']['schema'] == takeover_program.SCHEMA


# -- offline smoke (experiments/review-ladder/L3, "接管路径离线冒烟"): the paths the first online rounds broke -----------

@KERNEL
async def test_smoke_worker_error_message_and_truthless_first_packet(config, observation, tmp_path):
    """A program that raises: its message reaches takeover_result.reason (L3K r4 showed only 'KeyError'); no program is
    offered on the truthless first packet (L3PT-r4 g1 spent a slot there); a later truth read offers the start program."""
    observation['state']['right_ee_joint_state'] = np.array([.5], np.float32)
    bad = "def rescue(api):\n    return api.truth()['no_such_key']\n"
    asked = []

    def answer(packet, body):
        view = packet.get('takeover') or {}
        if view.get('required') and not asked:
            asked.append(packet['decision'])
            return rescue(packet, bad, steps=view['budget_steps'])
        return student(packet)
    teacher = FakeTeacher([answer])
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **BASE)
    cfgd['review']['takeover_program'] = {'budget_steps': 12, 'max_programs': 2,
                                          'triggers': {'truth': [], 'start': True, 'model': True}}
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        runtime.method.gripper_commands['right'] = 0.5
        await run_with_truth(runtime, observation, 16, truth_with_scene(dropped_after=5))
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    views = payloads(events, 'takeover_view')
    assert views and not views[0]['available'] and not views[0]['required']  # decision 0: no truth, nothing offered
    first = next(v for v in views if v['required'])
    assert first['origin'] == 'start' and first['decision'] >= 1
    [result] = payloads(events, 'takeover_result')
    assert result['status'] == 'error' and result['error_type'] == 'KeyError' and 'no_such_key' in str(result['reason'])
    assert result['why'] == 'error'  # env.success never counts: the gain is the success checks
    [program] = payloads(events, 'takeover_program')
    assert program['before']['success'] is False


def test_observed_only_runs_without_sim_truth_and_offers_from_the_first_packet():
    """User 2026-11-02: no round executes with truth read. Under observed_only review.sim_truth may be left out; then
    nothing in the takeover needs it, and anything that would read it is refused at validation."""
    advisory = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True,
                'triggers': {'truth': [], 'start': False, 'model': True}}
    skills = {**SKILLS_MODEL, 'truth_in_cell': False, 'primitives': []}
    review = {k: v for k, v in {**VALID, 'rescue_skills': skills, 'takeover_program': advisory}.items() if k != 'sim_truth'}
    done = validate_review(review)
    assert 'sim_truth' not in done and done['takeover_program']['observed_only'] is True
    for bad, word in (({**advisory, 'triggers': {'truth': ['truth_carry_slip'], 'start': False, 'model': True}}, 'truth trigger'),
                      ({**advisory, 'triggers': {'truth': [], 'start': True, 'model': True}}, 'truth trigger'),
                      ({**advisory, 'no_progress_steps': 50}, 'truth trigger'),
                      ({**advisory, 'recipes': {'the box': {'text': 'x', 'start': True}}}, 'truth trigger'),
                      ({k: v for k, v in advisory.items() if k != 'observed_only'}, 'only observed_only|must not be empty')):
        with pytest.raises(ValueError, match=word):
            validate_review({**review, 'rescue_skills': skills if bad.get('observed_only') else {**skills, 'truth_in_cell': True},
                             'takeover_program': bad})
    with pytest.raises(ValueError, match='primitives read the truth'):
        validate_review({**review, 'rescue_skills': {**skills, 'primitives': ['regrasp']}})  # move_to is truthless since sweep 79d535b5
    class Runtime:
        cfg = {'native_step_limit': 400, 'review': {k: v for k, v in done.items()}}
        sim_truth_latest = None
        class gate: step = 0
        observation = {'instruction': 'Fold the clothes neatly.'}
        events = []
        def emit(self, kind, payload): self.events.append((kind, payload))
    tp = takeover_program.TakeoverProgram.__new__(takeover_program.TakeoverProgram)
    tp.runtime = Runtime(); tp.cfg = {**takeover_program.DEFAULTS, **advisory,
                                     'recipes': {'Fold the clothes': {'text': 'evidence text', 'start': False, 'model': True}}}
    tp.locked = {}; tp.fired = None; tp.pending = None; tp.active = None; tp.cooldown = {}; tp.programs = []
    tp.counts = {'triggers': 0, 'programs': 0, 'required': 0, 'declined': 0}; tp.shown = 0; tp.started = False
    tp.last_result = None; tp.marks = None; tp.last_progress_step = None; tp.choices = 0
    class Brain: _rescue_cell = None
    view = tp.view(Brain(), {'request_id': 'a', 'decision': 0, 'native_step': 0}, True, None)
    assert view['available'] and view['origin'] == 'model' and view['evidence'] == 'evidence text'
    assert takeover_program._progress(None) == {'success': False, 'stage_count': 0, 'qualified': []}
    tp.record_choice({'request_id': 'a', 'decision': 0, 'takeover': view}, {'mode': 'student', 'reason': 'fine'})
    assert tp.runtime.events[-1][1]['situation']['success_checks'] is None  # nothing read, nothing recorded
    # with review.sim_truth configured the first, truthless packet offers the program too: under observed_only the host's
    # truth never gates availability (sweep_blocks 098ed2c6, merged in f25fb75c; L3N rounds 1 and 2 ran before this and waited)
    Runtime.cfg = {'native_step_limit': 400, 'review': {**done, 'sim_truth': TRUTH}}
    tp.pending = None
    assert tp.view(Brain(), {'request_id': 'b', 'decision': 0, 'native_step': 0}, True, None)['available']


@KERNEL
async def test_observed_only_episode_without_sim_truth_reads_nothing(config, observation, tmp_path):
    """An episode under observed_only with no review.sim_truth: no sim_truth event, the model's own program runs from
    the first packet, and its receipt comes back with no gain."""
    asked = []

    def answer(packet, body):
        view = packet.get('takeover') or {}
        if view.get('available') and not asked:
            asked.append(packet['decision'])
            return rescue(packet, STEP_RIGHT, steps=4)
        return student(packet)
    teacher = FakeTeacher([answer])
    base = {k: v for k, v in BASE.items() if k != 'sim_truth'}
    base['rescue_skills'] = {**SKILLS_MODEL, 'truth_in_cell': False, 'primitives': []}
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **base)
    cfgd['review']['takeover_program'] = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True, 'budget_steps': 12,
                                          'triggers': {'truth': [], 'start': False, 'model': True}}
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 12, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    assert not payloads(events, 'sim_truth')
    assert asked == [0]
    [program] = payloads(events, 'takeover_program')
    assert program['origin'] == 'model' and program['before'] == {'success': False, 'stage_count': 0, 'qualified': []}
    [result] = payloads(events, 'takeover_result')
    assert result['status'] == 'completed'
    seen = [teacher.latest_packet(body) for body in teacher.requests]
    shown = json.dumps([p.get('takeover') for p in seen]).lower()
    for word in ('truth', 'success', 'stage', 'qualif', 'simulator'):
        assert word not in shown, word


def test_a_passed_skill_locks_the_object_only_when_the_task_agrees():
    class Runtime:
        sim_truth_latest = {'objects': {'car': {'qualifies': False}, 't': {}}}
        class gate: step = 7
        events = []
        def emit(self, kind, payload): self.events.append((kind, payload))
    tp = takeover_program.TakeoverProgram.__new__(takeover_program.TakeoverProgram)
    tp.runtime = Runtime(); tp.locked = {}; tp.cfg = dict(takeover_program.DEFAULTS)
    tp.on_skill_check({'object': 'car', 'passed': True, 'measures': {}})
    assert tp.locked == {}  # passed, but the simulator says it does not qualify
    tp.on_skill_check({'object': 't', 'passed': True, 'measures': {'task_success_checks': [True, True, False]}})
    assert 't' in tp.locked and tp.runtime.events[-1][0] == 'takeover_locked'
    Runtime.sim_truth_latest['objects']['car']['qualifies'] = True
    tp.on_skill_check({'object': 'car', 'passed': True, 'measures': {}})
    assert set(tp.locked) == {'t', 'car'}


def test_holding_after_a_lock_requires_every_packet_with_the_rest_of_the_episode():
    class Runtime:
        cfg = {'native_step_limit': 400}
        sim_truth_latest = {'objects': {}, 'arms': {}}
        class gate: step = 100
        observation = {'instruction': 'Place all the objects into the box'}
        events = []
        def emit(self, kind, payload): self.events.append((kind, payload))
    tp = takeover_program.TakeoverProgram.__new__(takeover_program.TakeoverProgram)
    tp.runtime = Runtime(); tp.cfg = {**takeover_program.DEFAULTS, 'triggers': dict(takeover_program.TRIGGER_DEFAULTS),
                                     'recipes': {'into the box': {'text': 'pack', 'start': False, 'model': True}}, 'hold_after_lock': True}
    tp.locked = {}; tp.fired = None; tp.pending = None; tp.active = None; tp.programs = [{}, {}, {}]; tp.cooldown = {}
    tp.counts = {'triggers': 0, 'programs': 0, 'required': 0, 'declined': 0}; tp.shown = 0; tp.started = False; tp.last_result = None
    tp.marks = None; tp.last_progress_step = None
    class Brain: _rescue_cell = None
    tp.locked = {}
    view = tp.view(Brain(), {'request_id': 'a', 'decision': 5, 'native_step': 100}, True, Runtime.sim_truth_latest)
    assert not view['available'] and view['programs_left'] == 0  # three programs spent, nothing locked: the cap holds
    tp.locked = {'car': {'native_step': 90}}
    view = tp.view(Brain(), {'request_id': 'b', 'decision': 6, 'native_step': 100}, True, Runtime.sim_truth_latest)
    assert view['required'] and view['origin'] == 'locked_hold' and view['holding'] and view['budget_steps'] == 298
    assert view['programs_left'] is None and 'does not run again' in view['instructions']
    # round 7: with hold_after_program the first program's end holds the episode, locked or not
    tp.locked = {}; tp.cfg = {**tp.cfg, 'hold_after_lock': False, 'hold_after_program': True}; tp.programs = []
    view = tp.view(Brain(), {'request_id': 'c', 'decision': 7, 'native_step': 100}, True, Runtime.sim_truth_latest)
    assert view['available'] and not view['required'] and view['origin'] == 'model' and view['programs_left'] == 3
    tp.programs = [{}]
    view = tp.view(Brain(), {'request_id': 'd', 'decision': 8, 'native_step': 100}, True, Runtime.sim_truth_latest)
    assert view['required'] and view['origin'] == 'program_hold' and view['holding'] and view['budget_steps'] == 298
    assert view['programs_left'] is None and 'first program has run' in view['instructions']


def test_advisory_mode_offers_every_truthful_packet_and_never_requires():
    assert validate_review({**VALID, 'takeover_program': {'advisory': True, 'lock_mode': 'advise',
                                                          'triggers': {'truth': [], 'start': False, 'model': True}}})['takeover_program']['advisory'] is True
    with pytest.raises(ValueError, match='advisory excludes'):
        validate_review({**VALID, 'takeover_program': {'advisory': True, 'hold_after_lock': True}})
    with pytest.raises(ValueError, match='lock_mode'):
        validate_review({**VALID, 'takeover_program': {'lock_mode': 'never'}})
    class Runtime:
        cfg = {'native_step_limit': 400}
        sim_truth_latest = {'objects': {'car': {'pos': [0.45, 0.0, 0.5], 'qualifies': False}, 'shoe': {'pos': [0, 0, 0], 'qualifies': True}},
                            'arms': {'right': {'pos': [0.3, 0.0, 0.5], 'quat': [1, 0, 0, 0], 'opening': 0.3}}, 'stage_count': 1}
        class gate: step = 100
        observation = {'instruction': 'Place all the objects into the box'}
        events = []
        def emit(self, kind, payload): self.events.append((kind, payload))
    tp = takeover_program.TakeoverProgram.__new__(takeover_program.TakeoverProgram)
    tp.runtime = Runtime(); tp.cfg = {**takeover_program.DEFAULTS, 'advisory': True, 'lock_mode': 'advise',
                                     'triggers': {'truth': [], 'start': False, 'model': True},
                                     'recipes': {'into the box': {'text': 'evidence text', 'start': False, 'model': True}}}
    tp.locked = {'shoe': {'native_step': 50}}; tp.fired = None; tp.pending = None; tp.active = None; tp.programs = []; tp.cooldown = {}
    tp.counts = {'triggers': 0, 'programs': 0, 'required': 0, 'declined': 0}; tp.shown = 0; tp.started = False; tp.last_result = None
    tp.marks = None; tp.last_progress_step = None; tp.choices = 0
    class Brain: _rescue_cell = None
    view = tp.view(Brain(), {'request_id': 'a', 'decision': 3, 'native_step': 100}, True, Runtime.sim_truth_latest)
    assert view['available'] and not view['required'] and view['origin'] == 'model'
    assert view['situation']['held'] == {'right': {'object': 'car', 'distance_m': 0.0}} and view['situation']['placed'] == ['shoe']
    assert view['placed'] == ['shoe'] and view['locked'] == {} and view['evidence'] == 'evidence text'
    assert 'You decide' in view['instructions'] and 'nothing here forces' in view['instructions']
    tp.record_choice({'request_id': 'a', 'decision': 3, 'takeover': view}, {'mode': 'student', 'reason': 'OpenWAM is carrying fine'})
    assert tp.runtime.events[-1][0] == 'takeover_choice' and tp.runtime.events[-1][1]['mode'] == 'student'


def test_observed_only_shows_no_truth_and_is_copied_only_when_written():
    advisory = {'advisory': True, 'lock_mode': 'advise', 'triggers': {'truth': [], 'start': False, 'model': True}}
    assert 'observed_only' not in validate_review({**VALID, 'takeover_program': advisory})['takeover_program']
    skills = {**SKILLS_MODEL, 'truth_in_cell': False, 'primitives': []}
    review = {**VALID, 'rescue_skills': skills, 'takeover_program': {**advisory, 'observed_only': True}}
    done = validate_review(review)
    assert done['takeover_program']['observed_only'] is True and done['rescue_skills']['primitives'] == []
    with pytest.raises(ValueError, match='truth_in_cell'):
        validate_review({**review, 'rescue_skills': {**skills, 'truth_in_cell': True}})
    with pytest.raises(ValueError, match='truth_in_cell'):
        validate_review({**VALID, 'rescue_skills': {**skills, 'primitives': ['move_to']}, 'takeover_program': advisory})
    with pytest.raises(ValueError, match='needs advisory'):
        validate_review({**review, 'takeover_program': {'observed_only': True}})
    with pytest.raises(ValueError, match='must not be empty'):
        validate_review({**VALID, 'rescue_skills': {**SKILLS_MODEL, 'primitives': []}, 'takeover_program': advisory})
    truth = {'objects': {'block_0': {'pos': [0.1, 0.2, 0.8]}}, 'success_checks': [True, False], 'stage_count': 1, 'success': False,
             'arms': {'right': {'pos': [0.3, 0.0, 0.5], 'quat': [1, 0, 0, 0], 'opening': 0.3}}}
    class Runtime:
        cfg = {'native_step_limit': 400}
        sim_truth_latest = truth
        class gate: step = 100
        observation = {'instruction': 'Stack the three blocks with different textures.'}
        events = []
        def emit(self, kind, payload): self.events.append((kind, payload))
    tp = takeover_program.TakeoverProgram.__new__(takeover_program.TakeoverProgram)
    tp.runtime = Runtime(); tp.cfg = {**takeover_program.DEFAULTS, **advisory, 'observed_only': True,
                                     'recipes': {'Stack the three': {'text': 'evidence text', 'start': False, 'model': True}}}
    tp.locked = {}; tp.fired = None; tp.pending = None; tp.active = None; tp.cooldown = {}
    tp.programs = [{'summary': {'id': 'takeover-001', 'rows': 9, 'status': 'completed'}}]
    tp.counts = {'triggers': 0, 'programs': 0, 'required': 0, 'declined': 0}; tp.shown = 0; tp.started = False
    tp.last_result = {'id': 'takeover-001', 'rows': 9, 'status': 'completed', 'gain': {'done': True}, 'why': 'subgoal_done', 'value': {'moved': 1}}
    tp.marks = None; tp.last_progress_step = None; tp.choices = 0
    class Brain: _rescue_cell = None
    view = tp.view(Brain(), {'request_id': 'a', 'decision': 3, 'native_step': 100}, True, truth)
    assert view['available'] and not view['required'] and view['evidence'] == 'evidence text'
    assert set(view) == {'available', 'required', 'origin', 'budget_steps', 'programs_used', 'programs_left', 'last_result', 'evidence', 'instructions'}
    assert view['last_result'] == {'id': 'takeover-001', 'rows': 9, 'status': 'completed', 'error_type': None, 'reason': None, 'value': {'moved': 1}}
    shown = json.dumps(view).lower()
    for word in ('truth', 'success', 'reward', 'truncated', 'stage', 'qualif', 'block_0', 'simulator'):
        assert word not in shown, word
    tp.record_choice({'request_id': 'a', 'decision': 3, 'takeover': view}, {'mode': 'student', 'reason': 'fine'})
    assert tp.runtime.events[-1][1]['situation']['success_checks'] == [True, False]  # the record keeps it, offline
    # the host's truth reaches nothing on the execution path: no lock from a check the truth agrees with, no wait for the first read
    tp.runtime.sim_truth_latest = {**truth, 'objects': {'block_0': {'pos': [0.1, 0.2, 0.8], 'qualifies': True}}}
    tp.on_skill_check({'object': 'block_0', 'passed': True, 'skill': 'grip_drag_obs', 'measures': {}})
    assert tp.locked == {} and not tp.holding() and tp.runtime.events[-1][0] == 'takeover_lock_offline'
    before = tp.view(Brain(), {'request_id': 'b', 'decision': 4, 'native_step': 0}, True, None)
    assert before['available'] and before['budget_steps'] == view['budget_steps'] and before['programs_left'] == view['programs_left']


def test_a_holding_takeover_is_not_handed_back_by_the_guard():
    # pack round 7 (L3K7): the guard's handback_failed fired after every program and gave OpenWAM a 32-row chunk while the
    # takeover held the episode (4 to 6 chunks per episode); while holding, the hand-back must not make the cell unavailable
    from oeh_policy.review_rescue_cell import _unavailable
    class Guard: required = True
    class Takeover:
        held = False
        def holding(self): return self.held
    class Runtime:
        guard = Guard(); takeover_program = Takeover()
    class Brain:
        runtime = Runtime(); _rescue_after_cell = True
    packet = {'request_id': 'a', 'remaining_steps': 300}
    assert _unavailable(Brain(), packet) == 'a cell just ended: OpenWAM runs before another one'
    Brain._rescue_after_cell = False
    assert _unavailable(Brain(), packet) == 'the review guard requires OpenWAM to run its whole proposal now'
    Runtime.takeover_program.held = True
    Brain._rescue_after_cell = True
    assert _unavailable(Brain(), packet) is None
    assert _unavailable(Brain(), {**packet, 'remaining_steps': 0}) == 'no native steps remain'
    Runtime.takeover_program = None  # no takeover: the guard binds as before
    assert _unavailable(Brain(), {**packet}) == 'a cell just ended: OpenWAM runs before another one'


def test_skills_only_is_opt_in_and_needs_a_skill():
    """Store on WallX round 8: a takeover program must call one of the task's skills. Absent, the validated block has no such key."""
    advisory = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True, 'triggers': {'truth': [], 'start': False, 'model': True}}
    base = {k: v for k, v in VALID.items() if k != 'sim_truth'}
    skills = {**SKILLS_MODEL, 'truth_in_cell': False, 'primitives': ['locate', 'rack_insert_obs', 'headset_hang_obs'],
              'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'rack'}}
    plain_block = validate_review({**base, 'rescue_skills': skills, 'takeover_program': advisory})['takeover_program']
    assert 'skills_only' not in plain_block
    done = validate_review({**base, 'rescue_skills': skills, 'takeover_program': {**advisory, 'skills_only': True}})
    assert done['takeover_program']['skills_only'] is True
    assert {k: v for k, v in done['takeover_program'].items() if k != 'skills_only'} == plain_block
    with pytest.raises(ValueError, match='skills_only must be boolean'):
        validate_review({**base, 'rescue_skills': skills, 'takeover_program': {**advisory, 'skills_only': 'yes'}})
    with pytest.raises(ValueError, match='needs a review.rescue_skills primitive other than locate'):
        validate_review({**base, 'rescue_skills': {**skills, 'primitives': ['locate']}, 'takeover_program': {**advisory, 'skills_only': True}})


def test_a_skills_only_program_is_one_that_calls_a_listed_skill():
    names = takeover_program.skill_names({'primitives': ['locate', 'rack_insert_obs', 'laptop_check_obs', 'headset_hang_obs']})
    assert names == ['rack_insert_obs', 'laptop_check_obs', 'headset_hang_obs']
    assert takeover_program.skill_called('out = api.rack_insert_obs()\nresult = out', names)
    assert takeover_program.skill_called('r = api . headset_hang_obs ( budget=300 )', names)
    # rounds 5-7 random g1: 1-19-row moves at the lid, each a program
    assert not takeover_program.skill_called("api.eef('right', [0.16, 0.02, 1.03], q, 'closed', 5)\nresult = {'action': 'raised lid contact'}", names)
    assert not takeover_program.skill_called("r = api.locate('laptop')\nresult = r", names)  # a reading alone is not a skill
    assert not takeover_program.skill_called('', names) and not takeover_program.skill_called('api.rack_insert_obs()', [])


@KERNEL
async def test_under_skills_only_a_free_form_program_is_refused_and_uses_no_program(config, observation, tmp_path):
    """The model answers mode rescue with a hand move and no skill: refused with the rule's text (teacher_invalid), no takeover_program."""
    tried = []

    def answer(packet, body):
        view = packet.get('takeover') or {}
        if view.get('available') and not tried:
            tried.append(packet['decision'])
            return rescue(packet, STEP_RIGHT, steps=4)
        return student(packet)
    teacher = FakeTeacher([answer])
    base = {k: v for k, v in BASE.items() if k != 'sim_truth'}
    base['rescue_skills'] = {**SKILLS_MODEL, 'truth_in_cell': False, 'primitives': ['locate', 'rack_insert_obs'],
                             'locate': {'provider': 'perception', 'socket': str(tmp_path / 'none.sock'), 'prime_label': 'rack'}}
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **base)
    cfgd['review']['takeover_program'] = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True, 'budget_steps': 12, 'skills_only': True,
                                          'triggers': {'truth': [], 'start': False, 'model': True}}
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        await run_with_truth(runtime, observation, 12, lambda step, state: None)
    finally:
        await runtime.close()
        teacher.close()
    events = events_of(cfgd)
    assert tried and not payloads(events, 'takeover_program')
    assert any('must call one of api.rack_insert_obs' in str(p.get('error')) for p in payloads(events, 'teacher_invalid'))
