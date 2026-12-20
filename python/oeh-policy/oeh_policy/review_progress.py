"""Review ladder L3: the judgement of progress after a rescue cell, from public RGB and the EEF state (experiments/review-ladder/L3).

`review.rescue_progress: {socket}` needs `review.rescue_cell`. It adds to a rescue answer what the cell should achieve
(`rescue.watch`: an object in words and one expected effect) and `api.locate` in the cell. The object is measured on
the cell's first observation and on the first one after its end, through perception/review_locate.py. `judge` compares them,
without a model and without simulator truth, and the next packet the model sees has the result in
`rescue_cell.last_result.progress`.

A measurement that fails or does not hold together is `unknown`: the episode goes on as in L2. The result is an image estimate;
offline it is compared with `progress()` truth (ops/campaigns/review-ladder/actual.py). Absent: no packet field, schema, prompt,
event or file.

The thresholds come from real SAM3 on 202 queries of three recorded non-acceptance episodes (experiments/review-ladder/L3):
the multi-view 3D estimate alone called 26 of 85 still objects moved, mostly a large box and one of three identical bowls. The
mask in the fixed head camera, together with it, called 4 of 78 moved and all 10 that moved 3 cm or more.
"""
from __future__ import annotations

import asyncio
import math
import time

import numpy as np

from .contracts import encoded, plain
from .perception import review_locate
from .perception.public_locate import validate_params
from .review_guard import HOLD_MAX

EXPECT = ('moved', 'toward', 'lifted', 'held')
MIN_SCORE = .2
CAMERA = 'cam_head'  # fixed, so a mask's motion in it is the object's
MOVE_M = .015  # an object's estimated centre moved this far
MOVE_PX = 8  # and its mask in the head camera this far
AREA_CHANGE = .3  # a mask that changes more than this is not the same view of one object
REACH_M = .05  # beyond the rows' reach by more than this, it is another object
HELD_OPENING = .03  # a closed gripper measuring more than this holds something; empty it reads below 0.02
SETTLED = .02  # a gripper moving more than this per row is still closing: 0.1 per row for its first 6-8 rows
SCOPE = 'colour-image estimate of one object and the measured EEF state; not verified object or task state'


def enabled(cfg):
    return cfg.get('review', {}).get('rescue_progress') is not None


def validate_config(cfg):
    review = cfg.get('review', {})
    value = review.get('rescue_progress')
    if value is None:
        return
    if review.get('rescue_cell') is not True:
        raise ValueError('review.rescue_progress needs review.rescue_cell')
    if not isinstance(value, dict) or set(value) != {'socket'} or not isinstance(value['socket'], str) or not value['socket']:
        raise ValueError('review.rescue_progress takes exactly {socket: path}')


def decorate_tool(tool):
    rescue = next(option for option in tool['parameters']['properties']['rescue']['anyOf'] if option['type'] == 'object')
    rescue['required'].append('watch')
    rescue['properties']['watch'] = {
        'type': 'object', 'additionalProperties': False, 'required': ['object', 'expect', 'target', 'arm'],
        'description': 'What this cell should achieve: measured from the images before and after it.',
        'properties': {
            'object': {'type': 'string', 'minLength': 1, 'maxLength': 200},
            'expect': {'type': 'string', 'enum': list(EXPECT)},
            'target': {'anyOf': [{'type': 'null'}, {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2}]},
            'arm': {'anyOf': [{'type': 'null'}, {'type': 'string', 'enum': ['left', 'right']}]}}}
    return tool


def check_watch(watch, arms):
    if not isinstance(watch, dict) or set(watch) != {'object', 'expect', 'target', 'arm'}:
        raise ValueError('rescue.watch takes object, expect, target and arm')
    validate_params({'text_prompt': watch['object'], 'camera': CAMERA, 'min_score': MIN_SCORE})
    if watch['expect'] not in EXPECT:
        raise ValueError(f'rescue.watch.expect must be one of {list(EXPECT)}')
    target = watch['target']
    if watch['expect'] == 'toward':
        if (not isinstance(target, list) or len(target) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in target)):
            raise ValueError('rescue.watch.expect toward needs target: [x, y]')
    elif target is not None:
        raise ValueError('rescue.watch.target is null unless expect is toward')
    if watch['expect'] == 'held':
        if watch['arm'] not in arms:
            raise ValueError(f'rescue.watch.expect held needs arm: one of {list(arms)}')
    elif watch['arm'] is not None:
        raise ValueError('rescue.watch.arm is null unless expect is held')


def _centre(measure):
    if not isinstance(measure, dict) or not measure.get('found') or measure.get('geometry_error'):
        return None
    centre = measure.get('center_xyz')
    if centre is None or measure.get('centroid_rc') is None or not measure.get('area_px'):
        return None
    return np.asarray(centre, dtype=float)


def judge(watch, pre, post, eef, reach_m):
    """`advanced`, `not_advanced` or `unknown` from the two measurements and the measured state after the cell."""
    first, last = _centre(pre), _centre(post)
    result = {'pre_xyz': None if first is None else first.tolist(), 'post_xyz': None if last is None else last.tolist()}
    if watch['expect'] == 'held':
        state = eef[watch['arm']]
        result['measured_opening'] = state['opening']
        if last is not None:  # evidence only: identical objects and the gripper's own shadow make the words unreliable here
            result['distance_m'] = round(float(np.linalg.norm(last - np.asarray(state['position'], dtype=float))), 4)
        if state['gripper_command'] > HOLD_MAX:
            return {**result, 'verdict': 'not_advanced', 'why': 'the gripper is commanded open'}
        if abs(state['opening'] - state['previous_opening']) > SETTLED:
            return {**result, 'verdict': 'unknown', 'why': 'the gripper is still closing; it takes about 8 rows to settle'}
        if state['opening'] <= HELD_OPENING:
            return {**result, 'verdict': 'not_advanced', 'why': 'the closed gripper holds nothing'}
        return {**result, 'verdict': 'advanced', 'why': 'the closed gripper stopped on something'}
    if first is None or last is None:
        return {**result, 'verdict': 'unknown', 'why': 'the object was not measured before and after the cell'}
    delta = last - first
    shift = float(np.linalg.norm(np.asarray(post['centroid_rc'], dtype=float) - np.asarray(pre['centroid_rc'], dtype=float)))
    change = abs(post['area_px'] - pre['area_px']) / max(pre['area_px'], 1)
    result.update(displacement_m=[round(float(v), 4) for v in delta], mask_shift_px=round(shift, 1),
                  mask_area_change=round(change, 3))
    if change > AREA_CHANGE:
        return {**result, 'verdict': 'unknown', 'why': 'the masks before and after differ too much to be one view of it'}
    if float(np.linalg.norm(delta)) > reach_m:
        return {**result, 'verdict': 'unknown', 'why': 'further than these rows could move it: probably another object'}
    if watch['expect'] == 'moved':
        gain = float(np.linalg.norm(delta[:2]))
    elif watch['expect'] == 'lifted':
        gain = float(delta[2])
    else:
        target = np.asarray(watch['target'], dtype=float)
        gain = float(np.linalg.norm(first[:2] - target) - np.linalg.norm(last[:2] - target))
    result['gain_m'] = round(gain, 4)
    if gain >= MOVE_M and shift >= MOVE_PX:
        return {**result, 'verdict': 'advanced', 'why': f"{watch['expect']}: {gain:.3f} m, mask {shift:.0f} px"}
    return {**result, 'verdict': 'not_advanced', 'why': f"{watch['expect']}: {gain:.3f} m, mask {shift:.0f} px"}


def _opening(observation, arm):
    return float(np.asarray(observation['state'][f'{arm}_ee_joint_state'], dtype=float).ravel()[0])


def _eef(observation, arms, packet_eef, previous):
    return {arm: {'position': np.asarray(observation['state'][f'{arm}_ee_pose'], dtype=float).ravel()[:3].tolist(),
                  'opening': _opening(observation, arm), 'previous_opening': previous[arm],
                  'gripper_command': float(packet_eef[arm]['gripper_command'])} for arm in arms}


async def _locate(path, params, payload):
    return await asyncio.to_thread(review_locate.locate, path, params, payload)


async def _measure(path, watch, payload):
    """The measurement, or `{'error': ...}`: a failed measurement is a result."""
    params = {'text_prompt': watch['object'], 'camera': CAMERA, 'min_score': MIN_SCORE}
    started = time.monotonic()
    try:
        result = await _locate(path, params, payload)
    except Exception as exc:  # noqa: BLE001
        result = {'error': f'{type(exc).__name__}: {exc}'[:400]}
    return {**result, 'seconds': round(time.monotonic() - started, 3)}


class Progress:
    """One cell's measurements: started on its first observation, finished before the next packet the model sees."""

    def __init__(self, cell, watch):
        runtime = cell.runtime
        self.cell, self.watch, self.path = cell, watch, runtime.cfg['review']['rescue_progress']['socket']
        self.pre_step, self.post_step, self.post, self.post_id = runtime.observed_step, None, None, None
        self.pre_id = cell.authorization['observation_id']
        self.pre = asyncio.ensure_future(_measure(self.path, watch, review_locate.pack(runtime.observation)))
        self.seen = self.previous = {arm: _opening(runtime.observation, arm) for arm in cell.brain.arms}

    def turn(self):
        """Each fresh packet of the cell: the opening one observation before the last."""
        observation = self.cell.runtime.observation
        now = {arm: _opening(observation, arm) for arm in self.cell.brain.arms}
        if now != self.seen:
            self.previous, self.seen = self.seen, now

    def ended(self, packet_eef):
        """The cell's end: the observation to judge. Called once; a cell that ran no row has nothing to judge."""
        runtime = self.cell.runtime
        self.post_step, self.post_id = runtime.observed_step, runtime.review.observation_id
        self.post = review_locate.pack(runtime.observation)
        self.turn()
        self.eef = _eef(runtime.observation, self.cell.brain.arms, packet_eef, self.previous)
        self.reach = self.cell.used_rows * runtime.method.limits['row_max_translation_m'] + REACH_M

    async def finish(self, result):
        """Judge, seal, and leave the model's view in `result['progress']`."""
        cell, runtime = self.cell, self.cell.runtime
        pre, post = await self.pre, await _measure(self.path, self.watch, self.post)
        try:
            judged = judge(self.watch, pre, post, self.eef, self.reach)
        except (KeyError, TypeError, ValueError, IndexError) as exc:  # the service's answer: never the episode's problem
            judged = {'pre_xyz': None, 'post_xyz': None, 'verdict': 'unknown', 'why': f'{type(exc).__name__}: {exc}'[:200]}
        record = {'cell_id': cell.cell_id, 'status': result['status'], 'watch': self.watch,
                  'pre_observation_id': self.pre_id, 'post_observation_id': self.post_id, 'pre_step': self.pre_step,
                  'post_step': self.post_step, 'pre': pre, 'post': post, 'eef': self.eef, **judged}
        record = plain(record)
        (cell.directory / 'progress.json').write_bytes(encoded(record))
        runtime.emit('rescue_progress', record)
        result['progress'] = {**{key: record[key] for key in judged}, 'watch': self.watch,
                              'physical_effect_verified': False, 'scope': SCOPE}


async def settle(brain):
    """The pending judgement of the cell that ended, if any, before its result goes to the model."""
    progress, brain._rescue_progress = getattr(brain, '_rescue_progress', None), None
    if progress is not None and getattr(brain, '_rescue_result', None) is not None:
        await progress.finish(brain._rescue_result)


async def answer_locate(cell, rpc, packet):
    """`api.locate` in the cell: zero rows, on the latest observation; a failed measurement raises in the worker."""
    runtime = cell.runtime
    params = rpc['params']
    started = time.monotonic()
    try:
        validate_params(params)
        result = await _locate(runtime.cfg['review']['rescue_progress']['socket'], params,
                               review_locate.pack(runtime.observation))
    except Exception as exc:  # noqa: BLE001
        cell._reject(rpc, packet, exc, type(exc).__name__)
        return
    entry = {'sequence': rpc['sequence'], 'method': 'locate', 'params': params, 'status': 'measured', 'executed_rows': 0,
             'pre_observation_id': packet['observation_id'], 'native_step': runtime.gate.step, 'result': result,
             'seconds': round(time.monotonic() - started, 3)}
    cell.primitives.append(entry)
    runtime.emit('rescue_cell_primitive', {'cell_id': cell.cell_id, **entry})
    cell.cells.reply(rpc, result)
