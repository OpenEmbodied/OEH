"""Review ladder L1: the teacher's judgement of each chunk, recorded and never executed (experiments/review-ladder).

`review.judgement: true` adds a required `judgement` object to the teacher tool: the risk it sees in the candidate chunk
before execution, whether it expects an error after it, whether OpenWAM would recover from that error alone, and whether
it would intervene. The host removes the object before any existing validation or dispatch, so motion, the guard and
budgets are untouched, and records it as a `review_judgement` event; the offline step appends what actually happened
(ops/campaigns/review-ladder/actual.py, on this run's own observations and candidates). Absent/false: no packet field,
schema, prompt text, event or parsing change.
"""
from __future__ import annotations

import copy

RISK = ('low', 'medium', 'high')
RECOVERABLE = ('yes', 'no', 'not_applicable')
# The pilot's error types (gen-experience/first-bad-chunk/README.md), named in English; the table is the user's to confirm.
ERROR_TYPES = ('none', 'wrong_object', 'missed_grasp', 'premature_release', 'wrong_placement', 'eef_off_object',
               'stalled', 'repeated_motion', 'excess_motion_after_done', 'other')
MAX_REASON = 400


def enabled(cfg):
    return cfg.get('review', {}).get('judgement', False) is True


def validate_config(cfg):
    value = cfg.get('review', {}).get('judgement', False)
    if type(value) is not bool:
        raise ValueError('review.judgement must be boolean')
    if value and cfg.get('mode') != 'review':
        raise ValueError('review.judgement needs mode review')
    if value and cfg['review'].get('teacher', {}).get('channel', 'python') != 'python':
        raise ValueError('review.judgement is parsed by the python teacher channel only')


def schema():
    return {'type': 'object', 'additionalProperties': False,
            'description': 'Your judgement of the current fresh proposal. It is recorded only and changes nothing.',
            'required': ['risk_before', 'error_after', 'recoverable', 'intervene', 'error_type', 'reason'],
            'properties': {
                'risk_before': {'type': 'string', 'enum': list(RISK)},
                'error_after': {'type': 'boolean'},
                'recoverable': {'type': 'string', 'enum': list(RECOVERABLE)},
                'intervene': {'type': 'boolean'},
                'error_type': {'type': 'string', 'enum': list(ERROR_TYPES)},
                'reason': {'type': 'string', 'minLength': 1, 'maxLength': MAX_REASON}}}


def decorate_tool(tool):
    tool['parameters']['properties']['judgement'] = schema()
    tool['parameters']['required'].append('judgement')
    return tool


def check(judgement):
    """The judgement as recorded, or ValueError (refused like any schema error, so the teacher can correct it)."""
    if not isinstance(judgement, dict) or set(judgement) != set(schema()['required']):
        raise ValueError(f"judgement must have exactly {schema()['required']}")
    if judgement['risk_before'] not in RISK:
        raise ValueError(f'judgement.risk_before must be one of {list(RISK)}')
    for key in ('error_after', 'intervene'):
        if type(judgement[key]) is not bool:
            raise ValueError(f'judgement.{key} must be true or false')
    if judgement['recoverable'] not in RECOVERABLE:
        raise ValueError(f'judgement.recoverable must be one of {list(RECOVERABLE)}')
    if judgement['error_type'] not in ERROR_TYPES:
        raise ValueError(f'judgement.error_type must be one of {list(ERROR_TYPES)}')
    if (judgement['recoverable'] == 'not_applicable') == judgement['error_after']:
        raise ValueError('judgement.recoverable is not_applicable exactly when error_after is false')
    if (judgement['error_type'] == 'none') == judgement['error_after']:
        raise ValueError('judgement.error_type is none exactly when error_after is false')
    reason = judgement['reason']
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) or len(reason) > MAX_REASON:
        raise ValueError(f'judgement.reason must be 1..{MAX_REASON} characters')
    return copy.deepcopy(judgement)


def extract(runtime, arguments, packet, call_id):
    """Remove and record the judgement; a malformed one is refused before anything is recorded."""
    if not isinstance(arguments, dict) or 'judgement' not in arguments:
        raise ValueError('judgement is required')
    arguments = dict(arguments)
    judgement = check(arguments.pop('judgement'))
    proposal = packet.get('student_proposal') or {}
    runtime.emit('review_judgement', {
        'call_id': call_id, 'request_id': packet.get('request_id'), 'decision': packet.get('decision'),
        'observation_id': packet.get('observation_id'), 'candidate_id': packet.get('candidate_id'),
        'candidate_rows': proposal.get('rows'), 'native_step': getattr(getattr(runtime, 'gate', None), 'step', None),
        'judgement': judgement, 'scope': 'model judgement, recorded only; the host executes nothing from it'})
    return arguments
