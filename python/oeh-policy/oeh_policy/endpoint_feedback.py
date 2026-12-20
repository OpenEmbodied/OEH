"""Opt-in public EEF feedback for the last acknowledged native command prefix.

This diagnostic never authorizes motion, infers grasp/object success, or claims
an IK/collision cause. It requires a matching post-prefix public observation.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .contracts import digest


def enabled(cfg):
    return cfg.get('review', {}).get('executed_endpoint_feedback', False) is True


def validate_config(cfg):
    value = cfg.get('review', {}).get('executed_endpoint_feedback', False)
    if type(value) is not bool:
        raise ValueError('review.executed_endpoint_feedback must be boolean')
    if value and (cfg.get('mode') != 'planner' or cfg.get('benchmark', 'robodojo') != 'robodojo'):
        raise ValueError('executed_endpoint_feedback requires RoboDojo planner')


def record_native_receipt(runtime, action, state):
    """Only called after the existing gate validates this row's real receipt."""
    if not enabled(getattr(runtime, 'cfg', {})):
        return
    runtime.endpoint_native_receipt = None
    try:
        runtime.endpoint_native_receipt = {'native_step': runtime.gate.step,
            'command_sha256': digest(action), 'state_sha256': digest(state),
            'state': copy.deepcopy(state)}
    except (ValueError, TypeError):
        # The authoritative gate already validates its receipt. An optional
        # diagnostic must not invent a state or create another execution.
        return


def capture_receipt(runtime, rows, receipt, *, exec_id, mode, source):
    """Snapshot the acknowledged prefix endpoint, never an unexecuted target."""
    if not enabled(getattr(runtime, 'cfg', {})):
        return
    count = receipt.get('executed_steps') if isinstance(receipt, dict) else None
    end_step = getattr(runtime.gate, 'step', None)
    saved = {'execution_id': exec_id, 'mode': 'wam' if mode == 'student' else mode,
             'source': source, 'end_native_step': end_step, 'executed_steps': count,
             'status': 'unavailable', 'reason': 'unusable_receipt'}
    runtime.executed_endpoint_record = saved
    if (not isinstance(exec_id, str) or not exec_id or type(count) is not int
            or type(end_step) is not int or not isinstance(rows, list)
            or count < 0 or count > len(rows) or count > end_step
            or count > 0 and not isinstance(rows[count - 1], dict)):
        return
    if count == 0:
        saved['reason'] = 'no_executed_rows'
        return
    public_receipt = getattr(runtime, 'endpoint_native_receipt', None)
    if (not isinstance(public_receipt, dict) or public_receipt.get('native_step') != end_step
            or public_receipt.get('command_sha256') != digest(rows[count - 1])):
        saved['reason'] = 'matching_native_receipt_state_unavailable'
        return
    saved.update(status='awaiting_observation', reason=None,
                 start_native_step=end_step - count,
                 endpoint_command=copy.deepcopy(rows[count - 1]),
                 receipt_state=copy.deepcopy(public_receipt['state']),
                 receipt_state_sha256=public_receipt['state_sha256'])


def _pose(value):
    try:
        pose = np.asarray(value, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if pose.shape != (7,) or not np.isfinite(pose).all():
        return None
    norm = math.hypot(*pose[3:])
    if not math.isfinite(norm) or norm < 1e-12:
        return None
    return pose


def model_view(runtime):
    """Compact comparison of exact command versus one matched public state."""
    if not enabled(runtime.cfg):
        return None
    saved = getattr(runtime, 'executed_endpoint_record', None)
    if saved is None:
        return None
    keys = ('execution_id', 'mode', 'source', 'start_native_step', 'end_native_step', 'executed_steps')
    result = {key: copy.deepcopy(saved[key]) for key in keys if key in saved}
    result.update(status='unavailable', frame='env_relative_world',
                  scope='last_acknowledged_command_endpoint_vs_public_measured_EEF; not_object_effects_or_IK_diagnosis')
    if saved['status'] == 'unavailable':
        result['reason'] = saved['reason']
        return result
    end_step = saved['end_native_step']
    if (getattr(runtime, 'observed_step', None) != end_step
            or getattr(runtime.gate, 'step', None) != end_step
            or getattr(runtime.gate, 'pending', None) is not None
            or getattr(runtime, 'planner_observation_error', False)):
        result['reason'] = 'no_matching_post_prefix_observation'
        return result
    observation = getattr(runtime, 'observation', None)
    current_state = observation.get('state') if isinstance(observation, dict) else None
    if not isinstance(current_state, dict):
        result['reason'] = 'public_measured_state_unavailable'
        return result
    try:
        state_sha256 = digest(current_state)
    except (ValueError, TypeError):
        result['reason'] = 'invalid_public_measured_state'
        return result
    if state_sha256 != saved['receipt_state_sha256']:
        result['reason'] = 'public_state_differs_from_matched_receipt'
        return result
    state = saved['receipt_state']
    residuals = {}
    for arm in ('left', 'right'):
        command = _pose(saved['endpoint_command'].get(arm + '_ee_pose'))
        measured = _pose(state.get(arm + '_ee_pose'))
        if command is None or measured is None:
            residuals[arm] = {'status': 'unavailable', 'reason': 'invalid_or_missing_EEF_pose'}
            continue
        first = command[3:] / math.hypot(*command[3:])
        second = measured[3:] / math.hypot(*measured[3:])
        cosine = float(np.clip(abs(np.dot(first, second)), 0., 1.))
        position_error = math.dist(measured[:3], command[:3])
        if not math.isfinite(position_error):
            residuals[arm] = {'status': 'unavailable', 'reason': 'nonfinite_derived_residual'}
            continue
        residuals[arm] = {'status': 'measured',
                          'position_error_m': position_error,
                          'orientation_error_rad': 2 * math.acos(cosine)}
    result.update(status='matched_observation', measured_native_step=runtime.observed_step,
                  arms=residuals)
    return result
