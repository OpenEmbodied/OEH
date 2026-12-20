"""Opt-in decision references (exp/flywheel-rescue (d)): which experience note or rescue function a decision used.

`review.decision_refs: true` gives each first-packet task note a stable `note_id`, adds a required `decision_refs`
list to the teacher tool and asks the model to name the note/function it applies. The host removes the list before
any existing validation or dispatch, so motion, Memory and budgets are untouched, and records it as a
`decision_refs` event with what the host can check: whether the note was delivered in this episode, and whether a
rescue function was defined by an authorized Python cell. A reference is a model claim, never proof the lesson
held or helped. Absent/false: no packet field, schema, prompt text, event or parsing change.
"""
from __future__ import annotations

import ast
import copy

KINDS = ('experience_note', 'rescue_function')
MAX_REFS = 8


def enabled(cfg):
    return cfg.get('review', {}).get('decision_refs', False) is True


def validate_config(cfg):
    value = cfg.get('review', {}).get('decision_refs', False)
    if type(value) is not bool:
        raise ValueError('review.decision_refs must be boolean')
    if value and 'notes_store' not in cfg['review'] and cfg['review'].get('planner_python_cells') is not True:
        raise ValueError('review.decision_refs needs review.notes_store or review.planner_python_cells')
    if value and cfg['review'].get('teacher', {}).get('channel', 'python') != 'python':
        raise ValueError('review.decision_refs is parsed by the python teacher channel only')


def schema():
    return {'type': 'array', 'maxItems': MAX_REFS,
            'description': 'Experience notes (note_id from task_notes) or rescue functions (a def from an earlier '
                           'python_cell) this decision applies because their preconditions hold now; [] when none.',
            'items': {'type': 'object', 'additionalProperties': False,
                      'properties': {'kind': {'type': 'string', 'enum': list(KINDS)},
                                     'id': {'type': 'string', 'minLength': 1, 'maxLength': 128},
                                     'why_applicable': {'type': 'string', 'minLength': 1, 'maxLength': 400}},
                      'required': ['kind', 'id', 'why_applicable']}}


def decorate_tool(tool):
    tool['parameters']['properties']['decision_refs'] = schema()
    tool['parameters']['required'].append('decision_refs')
    return tool


def packet_notes(store, task, scope):
    """notes_store.notes_for plus each note's stable id: its line in the sealed notes.jsonl."""
    from .notes_store import PACKET_KEYS, V2_PACKET_KEYS, _active
    chosen = {id(note) for note in _active(store, task, scope, None)}
    return [{'note_id': 'note-'+str(index), **{key: note[key] for key in (
                V2_PACKET_KEYS if note.get('schema') == 'oeh.task_note.v2' else PACKET_KEYS)}}
            for index, note in enumerate(store['notes']) if id(note) in chosen]


def cell_functions(code):
    """Top-level function names a cell defines (host-side AST; the worker namespace is never read)."""
    return sorted(node.name for node in ast.parse(code).body if isinstance(node, ast.FunctionDef))


def extract(runtime, arguments, packet, call_id):
    """Remove and record the references; malformed lists are refused like any schema error."""
    if not isinstance(arguments, dict) or 'decision_refs' not in arguments:
        raise ValueError('decision_refs is required (use [] when no note or function applies)')
    arguments = dict(arguments)
    refs = arguments.pop('decision_refs')
    if not isinstance(refs, list) or len(refs) > MAX_REFS or any(
            not isinstance(r, dict) or set(r) != {'kind', 'id', 'why_applicable'} or r['kind'] not in KINDS
            or not isinstance(r['id'], str) or not 1 <= len(r['id']) <= 128
            or not isinstance(r['why_applicable'], str) or not 1 <= len(r['why_applicable']) <= 400 for r in refs):
        raise ValueError('decision_refs must be a list of {kind, id, why_applicable}')
    delivered = {n['note_id'] for n in getattr(runtime, 'flywheel_delivered_notes', [])}
    functions = set(getattr(runtime, 'flywheel_cell_functions', {}))
    recorded = [{**copy.deepcopy(r), 'host_check': (
        ('delivered_this_episode' if r['id'] in delivered else 'unknown_note_id') if r['kind'] == 'experience_note'
        else ('defined_by_authorized_cell' if r['id'] in functions else 'not_defined_by_any_authorized_cell'))}
        for r in refs]
    runtime.emit('decision_refs', {'call_id': call_id, 'request_id': packet.get('request_id'),
        'decision': packet.get('decision'), 'native_step': getattr(getattr(runtime, 'gate', None), 'step', None),
        'refs': recorded, 'scope': 'model claim of applied experience; not verification of the lesson or its effect'})
    return arguments


def record_cell(runtime, cell_id, code):
    """Functions an authorized cell defines become referable rescue functions for later decisions."""
    known = getattr(runtime, 'flywheel_cell_functions', None)
    if known is None:
        known = runtime.flywheel_cell_functions = {}
    for name in cell_functions(code):
        known.setdefault(name, cell_id)
