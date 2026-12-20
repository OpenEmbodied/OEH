"""Public-pose attribution must not promote a command or stale state to success."""
import copy
import asyncio
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from oeh_policy.endpoint_feedback import capture_receipt, model_view, record_native_receipt, validate_config


def runtime(*, active=True, step=10):
    state = {'left_ee_pose': [0., 0., .8, 0., 0., 0., 1.],
             'right_ee_pose': [.3, 0., .8, 0., 0., 0., 1.]}
    return SimpleNamespace(cfg={'mode': 'planner', 'benchmark': 'robodojo',
        'review': {'executed_endpoint_feedback': active}},
        gate=SimpleNamespace(step=step, pending=None), observed_step=step,
        observation={'state': state}, method=SimpleNamespace(limits={}), episode_id='episode')


def command(left_x):
    return {'left_ee_pose': [left_x, 0., .8, 0., 0., 0., 1.],
            'right_ee_pose': [.3, 0., .8, 0., 0., 0., -1.],
            'left_ee_joint_state': [.91], 'right_ee_joint_state': [1.]}


def record(current, rows, count):
    if type(count) is int and 0 < count <= len(rows):
        record_native_receipt(current, rows[count - 1], current.observation['state'])
    capture_receipt(current, rows, {'executed_steps': count}, exec_id='execution-1',
                    mode='eef', source='teacher')


def test_known_partial_uses_only_confirmed_prefix_not_requested_tail():
    current = runtime()
    rows = [command(.01), command(.02), command(.09)]
    record(current, rows, 2)
    feedback = model_view(current)
    assert feedback['status'] == 'matched_observation'
    assert feedback['start_native_step'] == 8
    assert feedback['executed_steps'] == 2
    assert feedback['arms']['left']['position_error_m'] == pytest.approx(.02)
    assert feedback['arms']['right']['position_error_m'] == pytest.approx(0.)
    assert feedback['arms']['right']['orientation_error_rad'] == pytest.approx(0.)
    assert 'endpoint_command' not in feedback and 'gripper' not in str(feedback)
    # Caller mutation cannot relabel an earlier confirmed endpoint.
    rows[1]['left_ee_pose'][0] = 10.
    assert model_view(current)['arms']['left']['position_error_m'] == pytest.approx(.02)


def test_pose_residual_and_quaternion_sign_equivalence_do_not_claim_task_success():
    current = runtime()
    current.observation['state']['left_ee_pose'][3:] = [0., 0., math.sin(.1), math.cos(.1)]
    record(current, [command(.097303)], 1)
    feedback = model_view(current)
    assert feedback['arms']['left']['position_error_m'] == pytest.approx(.097303)
    assert feedback['arms']['left']['orientation_error_rad'] == pytest.approx(.2)
    assert feedback['execution_id'] == 'execution-1'
    assert 'success' not in feedback and 'failed' not in feedback


@pytest.mark.parametrize('change', ['older', 'later', 'gate_advanced', 'pending', 'observation_error'])
def test_unmatched_or_pending_observation_never_exposes_a_residual(change):
    current = runtime()
    record(current, [command(.02)], 1)
    if change == 'older': current.observed_step -= 1
    if change == 'later': current.observed_step += 1
    if change == 'gate_advanced': current.gate.step += 1
    if change == 'pending': current.gate.pending = object()
    if change == 'observation_error': current.planner_observation_error = True
    feedback = model_view(current)
    assert feedback['status'] == 'unavailable'
    assert feedback['reason'] == 'no_matching_post_prefix_observation'
    assert 'arms' not in feedback


@pytest.mark.parametrize('count', [0, None, -1, 2, True])
def test_zero_or_unknown_receipt_clears_the_previous_diagnostic(count):
    current = runtime()
    record(current, [command(.02)], 1)
    assert 'arms' in model_view(current)
    record(current, [command(.09)], count)
    feedback = model_view(current)
    assert feedback['status'] == 'unavailable'
    assert 'arms' not in feedback
    assert feedback['reason'] == ('no_executed_rows' if type(count) is int and count == 0 else 'unusable_receipt')


@pytest.mark.parametrize('invalid', [None, [], [0.] * 7])
def test_invalid_public_pose_is_unknown_without_hiding_other_arm(invalid):
    current = runtime()
    current.observation['state']['left_ee_pose'] = invalid
    record(current, [command(.02)], 1)
    feedback = model_view(current)
    assert feedback['arms']['left']['status'] == 'unavailable'
    assert feedback['arms']['right']['status'] == 'measured'


def test_default_off_preserves_model_payload_and_does_not_store_endpoint():
    from oeh_policy.context.state_context import model_context
    current = runtime(active=False)
    record(current, [command(.02)], 1)
    assert not hasattr(current, 'executed_endpoint_record')
    assert model_view(current) is None
    packet = {'observation_id': 'observed', 'native_step': 10}
    assert 'executed_endpoint_feedback' not in model_context(current, packet)['framework_context']
    current.cfg['review']['executed_endpoint_feedback'] = True
    record(current, [command(.02)], 1)
    visible = model_context(current, packet)['framework_context']['executed_endpoint_feedback']
    assert visible['arms']['left']['position_error_m'] == pytest.approx(.02)


def test_configuration_rejects_silent_wrong_mode_or_non_boolean():
    valid = runtime().cfg
    validate_config(valid)
    for value in (None, 1, {}, 'true'):
        cfg = copy.deepcopy(valid)
        cfg['review']['executed_endpoint_feedback'] = value
        with pytest.raises(ValueError, match='must be boolean'):
            validate_config(cfg)
    for field, value in [('mode', 'review-stmem'), ('benchmark', 'robotwin')]:
        cfg = copy.deepcopy(valid)
        cfg[field] = value
        with pytest.raises(ValueError, match='requires RoboDojo planner'):
            validate_config(cfg)


def test_counter_match_alone_cannot_pair_the_wrong_command_or_changed_state():
    current = runtime()
    record_native_receipt(current, command(.03), current.observation['state'])
    capture_receipt(current, [command(.02)], {'executed_steps': 1}, exec_id='execution-1',
                    mode='eef', source='teacher')
    assert model_view(current)['reason'] == 'matching_native_receipt_state_unavailable'
    record(current, [command(.02)], 1)
    current.observation['state']['left_ee_pose'][0] += .001
    assert model_view(current)['reason'] == 'public_state_differs_from_matched_receipt'
    current.observation['state']['left_ee_pose'][0] = float('nan')
    assert model_view(current)['reason'] == 'invalid_public_measured_state'


def test_full_configuration_and_action_schema_preserve_explicit_opt_in(tmp_path, config):
    from oeh_policy.contracts import validate_config as validate_runtime
    from oeh_policy.context.action_contract import runtime_tool
    from test_review_mode import review_config
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    cfg['mode'] = 'planner'
    cfg['stmem'] = {**{key: '/fixture' for key in ('python', 'da3_checkpoint', 'sam3_checkpoint', 'calibration_file')},
                    'labels': ['object'], 'perception_seconds': .5}
    cfg['review']['executed_endpoint_feedback'] = True
    checked = validate_runtime(cfg)
    assert checked['review']['executed_endpoint_feedback'] is True
    with pytest.raises(ValueError, match='must be boolean'):
        validate_runtime({**cfg, 'review': {**cfg['review'], 'executed_endpoint_feedback': 1}})
    from oeh_policy.review import ReviewMethod
    current = SimpleNamespace(cfg=checked, method=ReviewMethod(checked))
    enabled_tool = runtime_tool(current)
    current.cfg['review'].pop('executed_endpoint_feedback')
    assert runtime_tool(current) == enabled_tool


@pytest.mark.asyncio
async def test_real_gate_receipt_binds_command_and_public_state_before_feedback():
    from oeh_policy.contracts import digest
    from oeh_policy.gateway import ExecutionGate
    from oeh_policy.runtime import RoboDojoContract, Runtime
    current = runtime(step=0)
    state = {**current.observation['state'], 'left_ee_joint_state': [.91], 'right_ee_joint_state': [1.]}
    current.observation = {'state': state}
    current.contract = RoboDojoContract()
    current.stmem = None
    current.escalation = current.takeover = None
    current.method.acknowledged = Mock()
    events = []
    current.gate = ExecutionGate(lambda kind, payload: events.append((kind, payload)),
                                 native_step_limit=300, deadline=None)
    context = SimpleNamespace(trace_id='trace', exec_id='execution-1', cancelled=asyncio.Event())
    row = command(.02)
    done = current.gate.offer([row], context, None)
    ticket = current.gate.before(row)
    assert not hasattr(current, 'endpoint_native_receipt')
    await Runtime.after_action(current, ticket, row, state, False)
    assert done.result() == {'executed_steps': 1}
    assert current.endpoint_native_receipt['state_sha256'] == digest(state)
    receipt = next(payload for kind, payload in events if kind == 'oeh_receipt')
    assert receipt['observation_sha256'] == current.endpoint_native_receipt['state_sha256']
    assert ticket['action_sha256'] == current.endpoint_native_receipt['command_sha256']
    current.observed_step = 1
    capture_receipt(current, [row], done.result(), exec_id='execution-1', mode='eef', source='teacher')
    assert model_view(current)['arms']['left']['position_error_m'] == pytest.approx(.02)
    prior = copy.deepcopy(current.endpoint_native_receipt)
    with pytest.raises(ValueError, match='matching authorization'):
        await Runtime.after_action(current, ticket, row, state, False)
    assert digest(current.endpoint_native_receipt) == digest(prior)
