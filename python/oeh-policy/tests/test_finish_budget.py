"""Public command budget agrees with executed path, without claiming physical success."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy.review import ReviewMethod, angle_between, quat_from_rotvec
from oeh_policy.runtime import Runtime
from oeh_policy.contracts import validate_review


@pytest.mark.parametrize('lift', [False, True])
@pytest.mark.parametrize('rotation', [0, .7])
def test_home_cost_matches_actual_segmented_home_rows(config, observation, lift, rotation):
    config['review'] = {'guard': {'home_lift': lift}, 'limits': {'home_max_steps': 3}}
    method = ReviewMethod(config)
    method.seed(observation['state'])
    method.gripper_commands = {'left': 1., 'right': 1.}
    current = copy.deepcopy(observation['state'])
    current['left_ee_pose'][:3] += [.12, -.03, -.11]
    current['right_ee_pose'][:3] += [-.06, .05, .04]
    current['left_ee_pose'][3:] = quat_from_rotvec([rotation, 0, 0])
    estimate = method.finish_budget(current, 50)
    n = estimate['home_command_steps']
    assert isinstance(n, int) and n > 3
    assert estimate['finish_reserve_steps'] == n + 3
    assert estimate['budget_slack'] == 50 - n - 3
    for steps in [3] * (n // 3) + ([n % 3] if n % 3 else []):
        rows = method.rows(dict(mode='home', steps=steps, observation_id='o', candidate_id='c', reason='return'),
                           None, current)
        current.update(rows[-1])
    for arm in method.arms:
        assert np.linalg.norm(current[arm+'_ee_pose'][:3] - method.home[arm+'_ee_pose'][:3]) < 1e-6
        assert angle_between(current[arm+'_ee_pose'][3:], method.home[arm+'_ee_pose'][3:]) < 1e-6
    assert estimate['additional_retreat_steps'] is None and estimate['advisory_only']


def test_opening_cost_negative_slack_and_unknown_targets(config, observation):
    method = ReviewMethod(config)
    method.seed(observation['state'])
    view = method.finish_budget(observation['state'], 2)
    assert view['home_command_steps'] == 0
    assert view['opening_command_steps'] == 1
    assert view['finish_reserve_steps'] == 4 and view['budget_slack'] == -2
    # This is a notification, not a new home precondition bypass or automatic movement.
    with pytest.raises(ValueError, match='open both'):
        method.rows(dict(mode='home', steps=1, observation_id='o', candidate_id='c', reason='return'),
                    None, observation['state'])
    method.home['left_ee_pose'][0] = 2
    view = method.finish_budget(observation['state'], 2)
    assert view['home_command_steps'] is None and view['budget_slack'] is None


@pytest.mark.parametrize('source,executed,enabled,expected', [
    ('teacher', 2, True, True), ('teacher', 0, True, False),
    ('harness', 2, True, False), ('teacher', 2, False, False)])
def test_student_receives_original_plus_primary_claim_only_after_execution(observation, source, executed, enabled, expected):
    runtime = SimpleNamespace(cfg={'review': {'student_subgoal': enabled}}, observation=observation,
        review=SimpleNamespace(previous={'source': source, 'executed_steps': executed, 'decision': 4,
            'assessment': {'current_subgoal': 'approach from above'}}))
    model_input = {**observation, 'prompt': observation['instruction']}
    before = copy.deepcopy(model_input)
    actual, info = Runtime._student_subgoal_input(runtime, model_input)
    assert actual['instruction'] == before['instruction'] + ('\ncurrent subgoal: approach from above' if expected else '')
    assert actual['prompt'] == actual['instruction']
    assert model_input['instruction'] == before['instruction']
    assert observation['instruction'] == before['instruction']
    assert info['source_decision'] == (4 if expected else None)


def test_reserve_config_rejects_ambiguous_or_invalid_allowances():
    for value in ({'tracking_margin_steps': True}, {'verification_steps': -1}, {'withdrawal_steps': 2}):
        with pytest.raises(ValueError, match='finish_reserve'):
            validate_review({'finish_reserve': value})
    with pytest.raises(ValueError, match='student_subgoal'):
        validate_review({'student_subgoal': 'yes'})


@pytest.mark.asyncio
async def test_fresh_review_candidate_rebinds_backend_after_receipt_settles(observation, backend):
    runtime = Runtime.__new__(Runtime)
    runtime.cfg = {'review': {'student_subgoal': True, 'call_seconds': 10, 'hold_reserve_s': 1},
                   'model_id': 'synthetic', 'max_chunk_steps': 32, 'action_limits': {}}
    runtime.observation = observation
    runtime.review = SimpleNamespace(previous={'source': 'teacher', 'executed_steps': 2, 'decision': 7,
        'assessment': {'current_subgoal': 'reposition above the object'}})
    runtime.contract = SimpleNamespace(model_observation=lambda r, p: p,
        review_chunk=lambda b: b.get_action(), validate_action=lambda row, limits: row)
    runtime.backend = backend
    runtime.gate = SimpleNamespace(step=10)
    events = []
    runtime.emit = lambda kind, payload: events.append((kind, payload))
    runtime.backend_input_sha256 = 'old'
    await runtime._review_candidate()
    assert backend.updates[-1]['instruction'] == observation['instruction'] + '\ncurrent subgoal: reposition above the object'
    model_event = next(p for k, p in events if k == 'model_call')
    assert model_event['input_sha256'] == runtime.backend_input_sha256
    assert runtime.student_instruction['source_decision'] == 7
    await runtime._review_candidate()
    assert len(backend.updates) == 1  # no duplicated suffix / unnecessary update
    assert 'current subgoal:' not in observation['instruction']


@pytest.mark.asyncio
async def test_subgoal_rebinding_uses_same_inference_deadline(observation):
    import time
    calls, stops, aborts = [], [], []
    runtime = Runtime.__new__(Runtime)
    runtime.cfg = {'review': {'student_subgoal': True, 'call_seconds': .04, 'hold_reserve_s': .01},
                   'model_id': 'synthetic'}
    runtime.observation = observation
    runtime.review = SimpleNamespace(previous={'source': 'teacher', 'executed_steps': 1, 'decision': 1,
        'assessment': {'current_subgoal': 'reposition'}})
    runtime.contract = SimpleNamespace(model_observation=lambda r, p: p,
        review_chunk=lambda b: calls.append('inference'))
    runtime.backend = SimpleNamespace(update_obs=lambda obs: time.sleep(.15),
        set_request_timeout=lambda seconds: None, abort_inference=lambda: aborts.append(1))
    runtime.gate = SimpleNamespace(stop=stops.append)
    runtime.emit = lambda *args: None
    runtime.backend_input_sha256 = 'old'
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await runtime._review_candidate()
    assert time.monotonic() - started < .12
    assert not calls and aborts == [1] and stops == ['vla_failed']
