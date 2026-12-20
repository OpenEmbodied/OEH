"""The host side of a program under the general profile: review_rescue_cell.RescueCell with the profile's api.

What differs from the frozen levels' cell, all of it in what a primitive may ask and how a gripper is commanded:

- ``api.state()`` reports the arms and the episode-start poses and nothing about objects, locks or a task;
- a gripper command is exact: ``keep`` repeats the last command as it was sent, ``open`` is the top of the command
  range, ``closed`` the bottom, ``set_opening`` the number given. No grip band or threshold decides anything;
- ``api.locate`` goes to oeh_policy.general.locate with the model's own text;
- no truth, pose, skill record or memo request exists (the worker may not even send one).
"""
from __future__ import annotations

import asyncio
import copy
import math

import numpy as np

from ..contracts import plain
from ..review import eef_view
from ..review_rescue_cell import GRIPPERS, RescueCell
from . import locate as general_locate
from .observation import with_cameras
from .profile import CLOSED, COMMAND_MIDPOINT, OPEN

SCOPE = ("end-effector poses and gripper values as the environment reports them, and the last gripper commands; no "
         "images, contacts or task state")
COMMANDS = {"open": OPEN, "closed": CLOSED}


class GeneralCell(RescueCell):

    def state(self, packet, exact=False):
        arms = self.brain.arms
        current = {arm: {key: copy.deepcopy(packet['current_eef'][arm][key])
                         for key in ('position', 'quaternion_wxyz', 'gripper_command')} for arm in arms}
        for arm in arms:
            current[arm]['gripper_state'] = float(np.asarray(
                self.runtime.observation['state'][f'{arm}_ee_joint_state'], dtype=float).ravel()[0])
        start = eef_view(self.runtime.method.home, None, arms)
        return plain({'native_step': self.runtime.gate.step, 'eef': current,
                      'start_eef': {arm: {key: start[arm][key] for key in ('position', 'quaternion_wxyz')} for arm in arms},
                      'cell_start_eef': {arm: {key: self.initial_eef[arm][key] for key in ('position', 'quaternion_wxyz')}
                                         for arm in arms},
                      'remaining_rows': self.row_budget - self.used_rows, 'scope': SCOPE})

    def _keep(self, packet, arm):
        # Only the label a kept command gets in the decision record; the rows carry the exact command (grip_command).
        return float(packet['current_eef'][arm]['gripper_command']) < COMMAND_MIDPOINT

    def _check_yaw_gate(self, params):
        raise ValueError('no such request under the general profile')

    @staticmethod
    def grip_command(rpc, ledger):
        """Every arm's exact gripper command for this primitive's rows: the last command unless the primitive says
        open, closed or a number."""
        params, method = rpc['params'], rpc['method']
        grips = {arm: float(value) for arm, value in ledger.items()}
        if method == 'skill_opening':
            grips[params['arm']] = float(params['command'])
        elif method == 'skill_eef2':
            for arm, pose in params['targets'].items():
                if pose.get('gripper') in COMMANDS:
                    grips[arm] = COMMANDS[pose['gripper']]
        elif params.get('gripper') in COMMANDS and params.get('arm') in grips:
            grips[params['arm']] = COMMANDS[params['gripper']]
        return grips

    def _skill_motion(self, method, params, target, arms, limits, packet):
        if method != 'skill_opening':
            return super()._skill_motion(method, params, target, arms, limits, packet)
        steps = params.get('steps')
        if type(steps) is not int or not 1 <= steps <= limits['correction_max_steps']:
            raise ValueError(f"set_opening takes 1..{limits['correction_max_steps']} rows")
        if set(params) != {'arm', 'command', 'steps'} or params['arm'] not in arms:
            raise ValueError(f'set_opening takes an arm of {list(arms)}, a command and rows')
        command = params['command']
        if type(command) not in (int, float) or not math.isfinite(command) or not CLOSED <= command <= OPEN:
            raise ValueError(f'a gripper command is a number from {CLOSED:g} (closed) to {OPEN:g} (open)')
        target[params['arm']]['gripper_closed'] = command < COMMAND_MIDPOINT
        return steps, 'gripper command rows'

    async def _locate_reply(self, message, packet):
        runtime = self.runtime
        spec = runtime.cfg['review']['rescue_skills']['locate']
        if getattr(runtime, 'general_locator', None) is None:
            runtime.general_locator = general_locate.make(spec)
        observation = getattr(runtime, 'observation', None)
        frame = {'observation': None if observation is None else with_cameras(observation, getattr(runtime, 'general_extras', None)),
                 'step': runtime.gate.step, 'attempt': str(getattr(runtime, 'output', '') or '')}
        try:
            reply, record = await asyncio.to_thread(general_locate.serve, runtime.general_locator, message['params'], frame)
        except (ValueError, KeyError, TypeError) as exc:
            self._reject(message, packet, f'locate: {exc}', 'ValueError')
            return
        if record is not None:
            runtime.emit('general_locate', {'cell_id': self.cell_id, 'request_id': packet['request_id'], **plain(record)})
        self.cells.reply(message, plain(reply))


assert set(COMMANDS) | {'keep'} == set(GRIPPERS)
