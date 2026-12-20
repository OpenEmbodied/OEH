"""Opt-in read-only `locate` for planner Python cells (exp/flywheel-rescue (b)).

Ported from research/robot-use-agent's PyRUA perception (`perception/pyrua_policy.py` -> pyrualean
`hosts.robodojo_tools.locate`, SAM3 + multi-camera colour). Input is ONLY the runtime's projected public
observation (`contracts.project_observation`: three RGB images and the pinned EEF pose/grip state); no depth,
calibration, segmentation, object state or other simulator truth exists there, and `colour_only` is forced so
pyrualean never looks for depth. The result is a measurement estimate from images, not verified task progress.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np

from ..contracts import CAMERAS, STATE

PROTOCOL = 'oeh.planner-python-cell.locate.v1'
SETTINGS_KEYS = {'sam3_checkpoint', 'cuda_device'}
MAX_RESULT_BYTES = 8192


def settings(cfg):
    return cfg.get('review', {}).get('planner_python_cell_locate')


def enabled(cfg):
    return settings(cfg) is not None


def validate_config(cfg):
    value = settings(cfg)
    if value is None:
        return
    if cfg.get('review', {}).get('planner_python_cells') is not True:
        raise ValueError('review.planner_python_cell_locate requires review.planner_python_cells')
    if (not isinstance(value, dict) or set(value) != SETTINGS_KEYS
            or not isinstance(value['sam3_checkpoint'], str) or not value['sam3_checkpoint']
            or type(value['cuda_device']) is not int or value['cuda_device'] < 0):
        raise ValueError('review.planner_python_cell_locate takes exactly {sam3_checkpoint: path, cuda_device: int}')


def validate_params(params):
    if not isinstance(params, dict) or set(params) != {'text_prompt', 'camera', 'min_score'}:
        raise ValueError('exact locate parameters required')
    if not isinstance(params['text_prompt'], str) or not 1 <= len(params['text_prompt'].strip()) <= 200:
        raise ValueError('locate text_prompt must be 1..200 characters')
    if params['camera'] not in CAMERAS:
        raise ValueError('locate camera must be a public RGB camera')
    if type(params['min_score']) not in (int, float) or not 0 <= params['min_score'] <= 1:
        raise ValueError('locate min_score must be in [0, 1]')


def public_observation(observation):
    """Exactly the projected RGB and EEF state; anything else in the source is dropped, never forwarded."""
    return {'vision': {camera: {'color': np.asarray(observation['vision'][camera]['color']).copy()}
                       for camera in CAMERAS},
            'state': {key: np.asarray(observation['state'][key]).copy() for key in STATE}}


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


class PublicRGBLocator:
    """pyrualean `locate` over the runtime's current projected observation; SAM3 loaded on first use."""

    def __init__(self, runtime, *, sam3=None, locate=None):
        self.runtime, self._sam3, self._locate = runtime, sam3, locate

    def _segmenter(self):
        if self._sam3 is None:
            from pyrualean.hosts.sam3_local import shared
            value = settings(self.runtime.cfg)
            self._sam3 = shared(value['sam3_checkpoint'], value['cuda_device'])
        return self._sam3

    def __call__(self, params):
        validate_params(params)
        if self._locate is None:
            from pyrualean.hosts.robodojo_tools import locate
            self._locate = locate
        obs = public_observation(self.runtime.observation)
        primitives = SimpleNamespace(env=SimpleNamespace(get_obs=lambda: obs), sam3_client=self._segmenter(),
                                     colour_only=True, _measured_heights={})
        result = plain(self._locate(primitives, params['text_prompt'], camera=params['camera'],
                                    min_score=float(params['min_score'])))
        result = dict(result, protocol=PROTOCOL,
                      scope='colour-image estimate from public RGB and EEF state; not verified object/task state')
        import json
        if len(json.dumps(result, allow_nan=False).encode()) > MAX_RESULT_BYTES:
            raise ValueError('locate result exceeds bounded size')
        return copy.deepcopy(result)
