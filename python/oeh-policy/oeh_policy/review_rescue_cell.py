"""Review ladder L2: one restricted rescue cell on `judgement.intervene` (experiments/review-ladder/L2).

`review.rescue_cell: true` adds `mode: "rescue"` to the teacher tool. The teacher's code runs in the planner cell worker
(its rlimits and AST checks, a fresh worker per cell) with the RescueApi of flywheel-architecture §4. Authorization binds
to the review decision packet, not to staged Context/TaskTree/STMem: request_id, observation_id, the candidate chunk's
hash, the frozen configuration, the row budget, the code's hash and each arm's pose at the cell's start.

The three safety properties, proved in tests/test_review_rescue_cell.py on the real Kernel:

- Unknown delivery is not replayed: a primitive whose outcome is not known ends the cell. Nothing re-proposes it, and the
  chunk of that packet is not executed either (runtime._review_harness holds and infers afresh).
- Receipt prefix: only rows with a matching authorization, receipt and execution hash count, and the next primitive waits
  for them and for a committed post-observation.
- The envelope does not renew: targets are measured from the poses at authorization, the budget only counts down.

An active cell owns the fresh packets it runs on: at most one primitive per packet, each through the ordinary validation,
guard and Kernel admission as an `eef` decision, and those packets never reach the model. When the cell ends the packet at
hand goes to the model with `rescue_cell.last_result`. That packet's chunk is OpenWAM's fresh one on the latest
observation, and no cell starts again until OpenWAM has run. Absent/false: no packet field, schema, prompt, event or file.
"""
from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import json
import math
import time

import numpy as np

from .code_execution.planner_cells import (PROTOCOL, RESCUE_LOCATE_METHODS, RESCUE_METHODS, PlannerCells, WorkerExited,
                                           validate_source)
from .contracts import digest, encoded, plain
from .review import angle_between, eef_view, validate_assessment, validate_teacher_response
from . import review_progress
from .general.profile import enabled as general_enabled


def _skills(cfg):
    """The module behind ``review.rescue_skills`` for this configuration: oeh_policy.general.skills under
    ``review.profile: general``, which imports no per-task module; oeh_policy.rescue_skills for every frozen level."""
    if general_enabled(cfg):
        from .general import skills
        return skills
    from . import rescue_skills
    return rescue_skills


def __getattr__(name):
    """``rescue_skills``, ``rescue_locate`` and ``tool_center`` as attributes of this module, loaded on first use: the
    frozen levels' code below names them through here, and the general profile never does."""
    if name in ('rescue_skills', 'rescue_locate'):
        import importlib
        return importlib.import_module('.' + name, __package__)
    if name == 'tool_center':
        from .sim_truth import tool_center
        return tool_center
    raise AttributeError(name)


# a gripper command at or below this is a grip: one value with rescue_skills (0.75), not the guard's 0.6 for OpenWAM's
# release check (pour round 3 std g1: a thick bottle held at command 0.672 read as open under 0.6 and was let go)
HOLD_MAX = 0.75  # = rescue_skills.HOLD_MAX (tests/test_general_profile.py checks they stay equal)

DEFAULT_ROWS = 4
HOME_EEF_PRIMITIVES = {'hang_mug_obs', 'restage_mug_obs', 'place_digit_obs', 'set_aside_digit_obs', 'flip_digit_obs', 'read_face_obs'}  # the state carries the episode's start pose for these
MAX_ROWS = 32
WORKER_SECONDS = 60  # from one wake of the worker to its next message; its CPU and memory rlimits are separate
MAX_VALUE, MAX_OUTPUT = 2048, 1024
MAX_MESSAGE = 400
GRIPPERS = ('keep', 'open', 'closed')
SKILL_MOTIONS = ('skill_eef', 'skill_hold', 'skill_opening', 'skill_eef2')  # review.rescue_skills: one step of a primitive, 1..correction_max_steps rows
# skill_eef2 (move_both): both arms' targets in one decision, each interpolated in the same rows
SCOPE = 'cell finished; its rows ran, whether they helped is not verified'
MISSING = object()


class TightEnough(Exception):
    """skill_opening's command means at least this tight: a grip already there is an answer, and no rows."""


class Unknown(RuntimeError):
    """The delivery of a primitive is not established: the cell ends and nothing is replayed."""


def enabled(cfg):
    return cfg.get('review', {}).get('rescue_cell', False) is True


def max_rows(cfg):
    return cfg.get('review', {}).get('rescue_cell_rows', DEFAULT_ROWS)


def validate_config(cfg):
    review = cfg.get('review', {})
    value = review.get('rescue_cell', False)
    if type(value) is not bool:
        raise ValueError('review.rescue_cell must be boolean')
    if not value:
        if 'rescue_cell_rows' in review:
            raise ValueError('review.rescue_cell_rows needs review.rescue_cell')
        return
    if cfg.get('mode') != 'review':
        raise ValueError('review.rescue_cell needs mode review')
    if review.get('judgement') is not True:
        raise ValueError('review.rescue_cell needs review.judgement: intervene is its trigger')
    rows = max_rows(cfg)
    lowest, highest = _skills(cfg).cell_row_limit(cfg, MAX_ROWS)
    if type(rows) is not int or not lowest <= rows <= highest:
        raise ValueError(f'review.rescue_cell_rows must be {lowest}..{highest}')
    teacher = review.get('teacher', {})
    if teacher.get('channel', 'python') != 'python':
        raise ValueError('review.rescue_cell is run by the python teacher channel only')
    if teacher.get('input_context'):
        raise ValueError('review.rescue_cell does not pass through a bounded input projection')
    if review.get('schedule', 'every_chunk') != 'every_chunk':
        raise ValueError('review.rescue_cell needs the every_chunk schedule')
    if review.get('guard', {}).get('hold_grip') is not True and not general_enabled(cfg):
        # under review.profile general "keep" is the last command itself (oeh_policy.general.cell), no grip band
        raise ValueError('review.rescue_cell needs review.guard.hold_grip: gripper "keep" is a kept grip')


def decorate_tool(tool, cfg):
    params = tool['parameters']
    params['properties']['mode']['enum'].append('rescue')
    params['properties']['steps']['description'] = f'With mode rescue: the rows the cell may use, 1..{max_rows(cfg)}.'
    params['properties']['rescue'] = {'anyOf': [{'type': 'null'}, {
        'type': 'object', 'additionalProperties': False, 'required': ['code'],
        'description': 'With mode rescue: Python defining def rescue(api). Null with every other mode.',
        'properties': {'code': {'type': 'string', 'minLength': 1, 'maxLength': 16384}}}]}
    params['required'].append('rescue')
    params['properties']['judgement']['description'] = (
        'Your judgement of the current fresh proposal. While rescue_cell.available is true, intervene true is answered '
        'with mode rescue and intervene false with any other mode.')
    if 'takeover_program' in cfg.get('review', {}):
        params['properties']['rescue']['anyOf'][1]['description'] += (
            ' Takeover program (packet field takeover): when takeover.required is true, mode rescue with code is the only '
            'valid answer; when takeover.available is true you may take over on your own; steps is at most '
            'takeover.budget_steps; follow takeover.instructions'
            + ('.' if cfg['review']['takeover_program'].get('observed_only') is True else ' and takeover.recipe.'))
    if cfg.get('review', {}).get('rescue_auto', {}).get('model') is True:
        params['properties']['rescue']['anyOf'][1]['description'] += (
            ' When the packet carries rescue_cell.required (a simulator truth trigger), mode rescue with code is the only '
            'valid answer until required.subgoal.done is true or required.chain.cells_left is 0; follow '
            'required.instructions.')
    if _skills(cfg).for_model(cfg):
        params['properties']['rescue']['anyOf'][1]['description'] += _skills(cfg).tool_text(cfg)
    return review_progress.decorate_tool(tool) if review_progress.enabled(cfg) else tool


def _methods(cfg):
    return RESCUE_LOCATE_METHODS if review_progress.enabled(cfg) else RESCUE_METHODS


def _model_methods(cfg):
    """What a model-written cell's source may name."""
    methods = _methods(cfg)
    return methods | frozenset(_skills(cfg).source_methods(cfg, True)) if _skills(cfg).for_model(cfg) else methods


def check_source(code, methods=RESCUE_METHODS):
    """The cell's source as refused input: bounded, AST-checked, one `rescue(api)`, nothing that moves by itself."""
    try:
        tree = validate_source(code, methods)
    except SyntaxError as exc:
        raise ValueError(f'rescue.code does not parse: {exc}') from exc
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'rescue']
    if len(found) != 1 or len(found[0].args.args) != 1 or found[0].args.vararg or found[0].args.kwarg \
            or found[0].args.kwonlyargs or found[0].args.defaults:
        raise ValueError('rescue.code must define exactly one def rescue(api) taking only api')
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == 'robot':
            raise ValueError('rescue.code uses api, the argument of rescue(api)')
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)) and not (
                isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            raise ValueError('rescue.code runs nothing at its top level; put the work inside rescue(api)')
    return tree


def view(cfg, runtime, available, reason=None, last_result=None):
    limits = runtime.method.limits
    result = {'available': available, 'max_rows': max_rows(cfg),
              'envelope': {'translation_m': limits['correction_max_translation_m'],
                           'rotation_rad': limits['correction_max_rotation_rad'], 'from': 'the pose at the cell start'},
              'row_max_translation_m': limits['row_max_translation_m'],
              'row_max_rotation_rad': limits['row_max_rotation_rad'],
              'correction_max_steps': limits['correction_max_steps']}
    if reason is not None:
        result['unavailable_reason'] = reason
    if last_result is not None:
        result['last_result'] = last_result
    return result


def _openwam_ran(packet):
    previous = packet.get('previous_result') or {}
    return previous.get('mode') == 'student' and previous.get('executed_steps', 0) > 0


def _ran_after_cell(brain, packet):
    """review.profile general: the base chunk in the packet's record ran after the last cell ended, not before it. A
    record from before the cell reaches a later packet when the packet the cell ended on closed with nothing executed
    (a cell that moved nothing on a packet then abandoned, or a cell whose first motion's delivery is not known)."""
    if not general_enabled(getattr(brain.runtime, 'cfg', None)):
        return True
    ended = getattr(brain, '_rescue_after_decision', None)
    ran = (packet.get('previous_result') or {}).get('decision')
    return ended is None or ran is None or ran >= ended


def _required(brain, packet):
    auto = getattr(brain.runtime, 'rescue_auto', None)
    return auto.required_for(packet) if auto is not None else None


def _takeover(brain):
    return getattr(brain.runtime, 'takeover_program', None)


def _unavailable(brain, packet, after_cell_ok=False):
    runtime = brain.runtime
    takeover = _takeover(brain)
    if getattr(brain, '_rescue_after_cell', False) and not after_cell_ok and _required(brain, packet) is None \
            and not (takeover is not None and takeover.holding()):
        return 'a cell just ended: OpenWAM runs before another one'
    # pack round 7 (L3K7): while the takeover holds the episode, the guard's hand-back must not give OpenWAM a chunk
    # (handback_failed fired after every program: 4 to 6 chunks of 32 rows per episode, 17-26% of the held rows)
    if runtime.guard is not None and runtime.guard.required and not (takeover is not None and takeover.holding()):
        return 'the review guard requires OpenWAM to run its whole proposal now'
    if general_enabled(getattr(runtime, 'cfg', None)):
        # review.profile general: the packet has no steps left to read, and where the takeover has no program to give
        # (the episode's programs are used, or one just ended) no cell is available either: one answer for both fields
        return takeover.unavailable(packet) if takeover is not None else None
    if packet.get('remaining_steps', 0) <= 0:
        return 'no native steps remain'
    return None


def _show(brain, packet):
    """Annotate the packet the model is about to see; the file beside it keeps what the model saw."""
    runtime = brain.runtime
    if getattr(brain, '_rescue_after_cell', False) and _openwam_ran(packet) and _ran_after_cell(brain, packet):
        brain._rescue_after_cell = False
    last_result, brain._rescue_result = getattr(brain, '_rescue_result', None), None
    takeover = _takeover(brain)
    if takeover is not None:
        # fold before availability: the program that just ended counts for holding() on this very packet (L3K7)
        takeover.fold(brain, packet, last_result)
    reason = _unavailable(brain, packet)
    packet['rescue_cell'] = view(runtime.cfg, runtime, reason is None, reason, last_result)
    if general_enabled(getattr(runtime, 'cfg', None)):
        from .general.profile import neutral
        packet['rescue_cell'] = neutral(packet['rescue_cell'])  # an unavailable_reason names the base policy
    required = _required(brain, packet)
    if required is not None:
        # Review ladder L3 H3e (oeh_policy.rescue_auto.model): a truth trigger's chain asks the model for the next cell.
        packet['rescue_cell']['required'] = required
    if takeover is not None:
        # Review ladder L3 (oeh_policy.takeover_program): the program's triggers, budget and truth on this packet.
        view_ = takeover.view(brain, packet, reason is None, runtime.sim_truth_latest)
        if view_ is not None:
            packet['takeover'] = view_
    directory = runtime.output / 'teacher' / 'rescue' / 'packets'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{packet['decision']:04d}.json"
    path.write_bytes(encoded(packet))
    runtime.emit('rescue_cell_packet', {'request_id': packet['request_id'], 'decision': packet['decision'],
                                        'available': reason is None, 'sha256': digest(packet),
                                        'artifact': str(path.relative_to(runtime.output))})


def _unknown_on(brain, packet):
    """Delivery is unknown on this open packet: the model is not asked about its chunk. The teacher gives the packet up;
    the harness holds instead of its fallback, and the next packet, on the latest observation, reports the result."""
    if getattr(brain.runtime, 'rescue_unknown_request', None) != packet['request_id']:
        return False
    brain.runtime.review.give_up(packet['request_id'], 'rescue_delivery_unknown')
    return True


async def before_model(brain, ctx, packet):
    """True when the active cell used this packet (the turn ends here); otherwise the packet is ready for the model."""
    cell = getattr(brain, '_rescue_cell', None)
    if cell is not None and await cell.run_turn(ctx, packet) == 'motion':
        return True
    state = brain.runtime.review
    if _unknown_on(brain, packet) or state.closed(packet['request_id']):
        return True  # the result stays for the next packet the model sees
    auto = getattr(brain.runtime, 'rescue_auto', None)
    if auto is not None and getattr(brain, '_rescue_cell', None) is None:
        # Review ladder L3 (oeh_policy.rescue_auto): a truth-triggered program cell owns this packet, or a chain ends here.
        if await auto.take(brain, ctx, packet) == 'motion' or _unknown_on(brain, packet) \
                or state.closed(packet['request_id']):
            return True
    if getattr(brain, '_rescue_progress', None) is not None:
        state.waiting.add(packet['request_id'])  # measuring on this packet is not a late teacher
        try:
            await review_progress.settle(brain)
        finally:
            state.waiting.discard(packet['request_id'])
        if state.closed(packet['request_id']):
            return True
    _show(brain, packet)
    return False


def retire(brain, reason):
    cell = getattr(brain, '_rescue_cell', None)
    if cell is not None:
        cell.end('expired', reason=reason)


def _validate_rescue(brain, packet, arguments, rescue):
    runtime = brain.runtime
    if arguments.get('request_id') != packet['request_id']:
        raise ValueError(f"request_id must equal {packet['request_id']!r} (the current proposal)")
    steps = arguments.get('steps')
    limit = min(max_rows(runtime.cfg), runtime.cfg['native_step_limit'] - runtime.gate.step)
    if type(steps) is not int or not 1 <= steps <= limit:
        raise ValueError(f'steps of a rescue is the rows the cell may use: 1..{limit}')
    if not isinstance(arguments.get('reason'), str) or not arguments['reason'].strip():
        raise ValueError('reason must be a non-empty English sentence')
    watching = review_progress.enabled(runtime.cfg)
    if not isinstance(rescue, dict) or set(rescue) != ({'code', 'watch'} if watching else {'code'}):
        raise ValueError('mode rescue needs rescue: {"code": ..., "watch": ...}' if watching
                         else 'mode rescue needs rescue: {"code": ...}')
    if watching:
        review_progress.check_watch(rescue['watch'], brain.arms)
    # The same takeover rule as an eef: an observed failure or a misaligned next intent.
    validate_assessment({**arguments, 'mode': 'eef'}, packet['decision'], first=not packet['task_started'])
    check_source(rescue['code'], _model_methods(runtime.cfg))


async def take(brain, ctx, packet, arguments, judgement, call_id):
    """Route one validated teacher answer: (arguments without `rescue`, None) for an ordinary decision, or start the
    cell: 'motion' when it moved (the packet is consumed), 'no_motion' when it moved nothing (the packet is asked again)."""
    if not isinstance(arguments, dict):
        raise ValueError('the decision must be a JSON object')
    arguments = dict(arguments)
    rescue = arguments.pop('rescue', MISSING)
    if rescue is MISSING:
        raise ValueError('rescue is required: null unless mode is rescue')
    available = packet['rescue_cell']['available'] and _unavailable(brain, packet) is None
    intervene = isinstance(judgement, dict) and judgement.get('intervene') is True
    takeover_ = _takeover(brain)
    if takeover_ is not None:
        if general_enabled(brain.runtime.cfg):  # the record says what the check below holds, whatever the settings
            takeover_.record_choice(packet, arguments, available=available)
        else:
            takeover_.record_choice(packet, arguments)  # L3H: every decision point, whatever the mode
    required = _required(brain, packet)
    if arguments.get('mode') != 'rescue':
        if rescue is not None:
            raise ValueError('rescue must be null unless mode is rescue')
        if required is not None and available:
            brain.runtime.rescue_auto.model_declined(packet)
            raise ValueError('rescue_cell.required is set: the simulator truth trigger needs a rescue cell on this packet; '
                             'answer mode rescue with code (judgement.intervene true) until required.subgoal.done')
        takeover = _takeover(brain)
        if takeover is not None and available and takeover.required_for(packet):
            takeover.declined(packet)
            raise ValueError(f"takeover.required is set ({takeover.origin_for(packet)}): answer mode rescue with code "
                             f"(judgement.intervene true), up to takeover.budget_steps rows")
        if intervene and available:
            raise ValueError('judgement.intervene true is answered with mode rescue while a cell is available; '
                             'answer intervene false to use another mode')
        return arguments, None
    if not available:
        raise ValueError('no rescue cell is available for this decision: '
                         + (_unavailable(brain, packet) or packet['rescue_cell'].get('unavailable_reason') or ''))
    if not intervene:
        raise ValueError('mode rescue needs judgement.intervene true')
    _validate_rescue(brain, packet, arguments, rescue)
    takeover = _takeover(brain)
    if takeover is not None:
        if not packet.get('takeover', {}).get('available'):
            raise ValueError('no takeover program is available on this packet (budget, programs or a program in flight)')
        if takeover.cfg.get('skills_only'):  # opt-in (review.takeover_program.skills_only): a program is for one of the task's skills
            from . import takeover_program
            names = takeover_program.skill_names(brain.runtime.cfg['review'].get('rescue_skills'))
            if not takeover_program.skill_called(rescue['code'], names):
                raise ValueError('a takeover program here must call one of ' + ', '.join(f'api.{n}' for n in names)
                                 + ': other hand moves go through mode eef or edit, which use no program '
                                 '(answer judgement.intervene false with that mode)')
        if arguments['steps'] > takeover.budget_now():
            raise ValueError(f"steps of the takeover program is at most takeover.budget_steps ({takeover.budget_now()})")
    state = brain.runtime.review
    await state.wait_window(packet['request_id'])  # no harness hold is in flight when the cell's accounting starts
    if (state.closed(packet['request_id']) or state.observation_id != packet['observation_id']
            or state.candidate_id != packet['candidate_id']):
        raise ValueError('the rescue is for a proposal that is no longer current')
    # review.profile general: a program's rows are held to the wrist-turn rule like a decision of the model's own (the
    # frozen levels exempt a takeover program from it); the hand-back rule stays replaced by the program's row budget.
    wrist_exempt = takeover is not None and not general_enabled(brain.runtime.cfg)
    cell = _cell_class(brain.runtime.cfg)(
        brain, packet, rescue['code'], arguments, call_id, rescue.get('watch'),
        exempt=(('handback', 'wrist_turn') if wrist_exempt else ('handback',)) if required is not None or takeover is not None else (),
        skills='model' if _skills(brain.runtime.cfg).for_model(brain.runtime.cfg) else None)
    brain._rescue_cell = cell
    if required is not None:
        brain.runtime.rescue_auto.model_cell(brain, packet, cell)
    if takeover is not None:
        takeover.authorize(brain, packet, cell)
    status = await cell.run_turn(ctx, packet)
    if status == 'motion' or _unknown_on(brain, packet):
        return arguments, 'motion'
    # Over without a row on its own packet: the same packet, no second cell.
    result, brain._rescue_result = brain._rescue_result, None
    correction = 'The cell has ended. Submit a robodojo_execute call for the same packet, without a cell.'
    if takeover is not None and general_enabled(brain.runtime.cfg):
        # review.profile general: the program ended on this very packet, so it is counted here and its cooldown runs
        # from this decision. The packet is asked again as it was shown, and it still says a program is available:
        # the correction says what holds now, so that the model's judgement is recorded as it is.
        takeover.fold(brain, packet, result)
        correction = ('Your program has ended without moving the robot. No program may start on this packet now, '
                      'whatever its fields said when it was shown: answer the same packet with another mode, and '
                      'judgement.intervene as you judge it, true or false.')
    brain.context_controller.add_feedback(brain, {
        'rescue_result': result, 'no_execution': not result['acknowledged_rows'], 'request_id': packet['request_id'],
        'correction': correction})
    return arguments, 'no_motion'


def _lazy(name):
    """A module attribute set from outside (a test's stand-in) first, else the lazily imported one."""
    return globals()[name] if name in globals() else __getattr__(name)


def _cell_class(cfg):
    if general_enabled(cfg):
        from .general.cell import GeneralCell
        return GeneralCell
    return RescueCell


class RescueCell:
    """One authorized cell: from one review decision packet to its end. Touched only on the runtime's event loop."""

    def __init__(self, brain, packet, code, arguments, call_id, watch=None, cell_id=None, exempt=(), skills=None):
        self.brain, self.runtime = brain, brain.runtime
        self.exempt = tuple(exempt)  # guard rules this cell's rows are not held to (program cells only)
        runtime, state = self.runtime, self.runtime.review
        self.packet_id, self.code = packet['request_id'], code
        self.row_budget = arguments['steps']
        self.assessment = copy.deepcopy(arguments['assessment'])
        self.used_rows, self.awaiting, self.ended = 0, None, False
        self.request_at = packet['request_id']
        self.at_decision = packet['decision']  # the decision of the packet the cell is on (read under the profile)
        self.primitives = []
        self.start_step = runtime.gate.step
        self.start_holds = state.counters['hold_steps']
        self.configuration = runtime.identity['configuration_sha256']
        self.initial_eef = copy.deepcopy(packet['current_eef'])
        self.cell_id = f"rescue-{packet['decision']:04d}" if cell_id is None else cell_id
        self.directory = runtime.output / 'teacher' / 'rescue' / self.cell_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.authorization = {
            'protocol': PROTOCOL, 'cell_id': self.cell_id, 'request_id': packet['request_id'],
            'decision': packet['decision'], 'observation_id': packet['observation_id'],
            'candidate_id': packet['candidate_id'], 'candidate_sha256': digest(state.candidate),
            'configuration_sha256': self.configuration, 'native_step': self.start_step,
            'initial_eef': self.initial_eef, 'row_budget': self.row_budget,
            'code_sha256': hashlib.sha256(code.encode()).hexdigest(), 'origin_call_id': call_id,
            'reason': arguments['reason'].strip()[:1000], 'assessment': self.assessment,
            'scope': 'computation authority only; each motion still needs its own validation, guard and Kernel admission'}
        (self.directory / 'source.py').write_text(code, encoding='utf-8')
        (self.directory / 'authorization.json').write_bytes(encoded(self.authorization))
        runtime.emit('rescue_cell_authorized', {**self.authorization, 'source': code})
        # review.rescue_skills: 'model' or 'program' for a cell whose api has the primitives; their geometry runs in the
        # worker, and an 80-row call takes more of the worker's lifetime CPU than a short cell.
        extra = {} if skills is None else {'skills': _skills(runtime.cfg).worker_config(runtime.cfg, skills == 'model',
                                                                                     runtime.method.limits)}
        self.cells = PlannerCells(self.directory / 'worker', enabled=True, line_budget=10000,
                                  cpu_seconds=2 if skills is None else 10,
                                  memory_bytes=256 * 1024 * 1024, methods=_methods(runtime.cfg), **extra)
        self.cells.submit(self.cell_id, code + '\nresult = rescue(robot)\n')
        self.progress = review_progress.Progress(self, watch) if watch is not None else None
        self.last_eef = self.initial_eef

    # -- the end of a cell ---------------------------------------------------------------------------------------

    def _boundary_known(self):
        """Every native row since the authorization has an authorized, received and executed hash, and each is either
        one of this cell's or a harness hold."""
        runtime, state = self.runtime, self.runtime.review
        if runtime.gate.pending is not None or runtime.gate.inflight is not None or runtime.executing is not None:
            return False
        holds = state.counters['hold_steps'] - self.start_holds
        if runtime.gate.step != self.start_step + self.used_rows + holds:
            return False
        rows = {key: {} for key in ('oeh_receipt', 'action_executed')}
        tickets = []
        for event in runtime.events:
            if event['kind'] == 'native_action_authorized' and event['payload']['step'] >= self.start_step:
                tickets.append(event['payload'])
            elif event['kind'] in rows:
                rows[event['kind']][event['payload']['trace_id']] = event['payload']
        if len(tickets) != runtime.gate.step - self.start_step:
            return False
        return all(t['trace_id'] in rows['oeh_receipt'] and t['trace_id'] in rows['action_executed']
                   and rows['oeh_receipt'][t['trace_id']]['executed_action_sha256'] == t['action_sha256']
                   and rows['action_executed'][t['trace_id']]['sha256'] == t['action_sha256'] for t in tickets)

    def end(self, status, *, error_type=None, value=None, output='', reason=None):
        if self.ended:
            return
        self.ended = True
        brain, runtime = self.brain, self.runtime
        brain._rescue_cell = None
        brain._rescue_after_cell = True
        brain._rescue_after_decision = self.at_decision
        if status == 'unknown':
            runtime.rescue_unknown_request = self.request_at
        worker_closed = True
        try:
            self.cells.close(reason or status)
        except RuntimeError:
            worker_closed = False  # the worker has no motion authority either way: nothing replies to it again
        result = {'cell_id': self.cell_id, 'status': status, 'error_type': error_type, 'value': value, 'output': output,
                  'requested_row_budget': self.row_budget, 'acknowledged_rows': self.used_rows,
                  'origin_request_id': self.packet_id, 'origin_native_step': self.start_step,
                  'native_step': runtime.gate.step, 'physical_effect_verified': False, 'scope': SCOPE}
        if reason is not None:
            result['reason'] = reason
        if not worker_closed:
            result['worker_closed'] = False
        raw = dict(result)
        if len(json.dumps(result['value'], ensure_ascii=True).encode()) > MAX_VALUE:
            result['value'], result['value_status'] = None, 'omitted: over the bound; the full value is in the attempt'
        if len(result['output']) > MAX_OUTPUT:
            result['output'], result['output_truncated'] = result['output'][:MAX_OUTPUT], True
        brain._rescue_result = result
        if self.progress is not None and self.used_rows:
            self.progress.ended(self.last_eef)
            brain._rescue_progress = self.progress
        (self.directory / 'result.json').write_bytes(encoded(raw))
        (self.directory / 'primitives.json').write_bytes(encoded(self.primitives))
        runtime.emit('rescue_cell_result', {**raw, 'primitives': len(self.primitives),
                                            'pre_observation_id': self.authorization['observation_id'],
                                            'post_observation_id': runtime.review.observation_id})

    # -- authority -----------------------------------------------------------------------------------------------

    def _expired(self, packet):
        """Why this cell has no authority at this packet, or None."""
        runtime, state = self.runtime, self.runtime.review
        if runtime.identity['configuration_sha256'] != self.configuration or digest(runtime.cfg) != self.configuration:
            return 'configuration_changed'
        if runtime.gate.stopped or getattr(runtime, 'closed', False) or state.closed(packet['request_id']):
            return 'decision_closed'
        if runtime.gate.deadline is not None and time.monotonic() >= runtime.gate.deadline:
            return 'deadline'
        if runtime.gate.step >= runtime.cfg['native_step_limit']:
            return 'native_steps_spent'
        # A row that is neither this cell's nor a harness hold moved the arm from under the cell.
        holds = state.counters['hold_steps'] - self.start_holds
        if state.window.is_set() and runtime.gate.step != self.start_step + self.used_rows + holds:
            return 'foreign_rows'
        return None

    def _settle(self, packet):
        """The last primitive's reply: only after its receipts match and a post-observation is committed."""
        if self.awaiting is None:
            return
        runtime = self.runtime
        if runtime.observed_step != runtime.gate.step or not self._boundary_known():
            raise Unknown('no matching receipts or post-observation for the last primitive')
        rpc, entry = self.awaiting
        entry['post_observation_id'] = packet['observation_id']
        self.cells.reply(rpc, {'status': 'known_receipt', 'executed_rows': entry['executed_rows'],
                               'native_step': runtime.gate.step, 'state': self.state(packet),
                               'physical_effect_verified': False})
        self.awaiting = None

    def state(self, packet, exact=False):
        current = {arm: {key: copy.deepcopy(packet['current_eef'][arm][key])
                         for key in ('position', 'quaternion_wxyz', 'gripper_command')} for arm in self.brain.arms}
        if exact:
            for arm, pose in self._exact_eef().items():
                current[arm].update(pose)
        for arm in self.brain.arms:
            # not a measured width (pack 2b0ce9d8): RoboDojo's per-row gripper target, the command held within 0.2 of the
            # measured opening (control_manager.process_gripper_val), about one row behind; under a closed command > 0.05
            # means something is between the fingers, 0 empty or slipped. A threshold aid only: held is decided by
            # co-motion or the images. The name stays so existing programs keep working.
            current[arm]['gripper_opening'] = float(np.asarray(
                self.runtime.observation['state'][f'{arm}_ee_joint_state'], dtype=float).ravel()[0])
        takeover = getattr(self.runtime, 'takeover_program', None)
        return plain({'native_step': self.runtime.gate.step, 'eef': current,
                      'initial_eef': {arm: {key: self.initial_eef[arm][key] for key in ('position', 'quaternion_wxyz')}
                                      for arm in self.brain.arms},
                      'remaining_rows': self.row_budget - self.used_rows,
                      # round 5: objects the takeover locked (placed to the task's satisfaction), with their position at
                      # the lock; the skills refuse to touch them. Proprioception-only skills read this, never the truth.
                      'locked': {label: {'pos': entry.get('pos')} for label, entry in (takeover.locked if takeover and takeover.enforcing() else {}).items()},
                      'placed': sorted(takeover.locked) if takeover and not takeover.enforcing() else [],
                      'scope': 'measured link6 poses and gripper openings, the last gripper commands; no images, contacts or task state',
                      # the episode's start pose, which hang_mug_obs, restage_mug_obs and place_digit_obs send an arm back to (the cell's initial_eef is where this cell began)
                      **({'home_eef': {arm: {key: value for key, value in pose.items() if key != 'rpy_deg'} for arm, pose in eef_view(self.runtime.method.home, None, self.brain.arms).items()}}
                         if HOME_EEF_PRIMITIVES & set((_lazy("rescue_skills").config(self.runtime.cfg) or {}).get('primitives', ())) and self.runtime.method.home is not None else {}),
                      # review.rescue_skills.arrange_wrist_check false: place_digit_obs makes no wrist half-turn check
                      **({'arrange_wrist_check': False} if (_lazy("rescue_skills").config(self.runtime.cfg) or {}).get('arrange_wrist_check') is False else {}),
                      # review.rescue_skills.arrange_home_wrist false: the arrange skills send an arm home with its wrist still down
                      **({'arrange_home_wrist': False} if (_lazy("rescue_skills").config(self.runtime.cfg) or {}).get('arrange_home_wrist') is False else {}),
                      # review.rescue_skills.arrange_place_rows: place_digit_obs's and set_aside_digit_obs's rows a call
                      **({'arrange_place_rows': (_lazy("rescue_skills").config(self.runtime.cfg) or {})['arrange_place_rows']}
                         if 'arrange_place_rows' in (_lazy("rescue_skills").config(self.runtime.cfg) or {}) else {})})

    # -- one primitive -------------------------------------------------------------------------------------------

    def _stamp(self, packet):
        """The origin's assessment under each primitive's rows: the takeover rule holds for the whole cell."""
        assessment = copy.deepcopy(self.assessment)
        if assessment['execution_status'] == 'not_started' and packet['task_started']:
            assessment['execution_status'] = 'uncertain'
        return assessment

    def _pose(self, value):
        if not isinstance(value, dict) or set(value) - {'position', 'quaternion_wxyz', 'gripper_command'}:
            raise ValueError('pose is {"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}')
        position, quaternion = value.get('position'), value.get('quaternion_wxyz')
        for item, size, name in ((position, 3, 'position'), (quaternion, 4, 'quaternion_wxyz')):
            if (not isinstance(item, list) or len(item) != size
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in item)):
                raise ValueError(f'pose.{name} must be {size} finite numbers')
        return position, quaternion

    def _keep(self, packet, arm):
        return round(float(packet['current_eef'][arm]['gripper_command']), 3) <= HOLD_MAX

    def _measured(self, packet, arm):
        now = packet['current_eef'][arm]
        return {'position': list(now['position']), 'quaternion_wxyz': list(now['quaternion_wxyz']),
                'gripper_closed': self._keep(packet, arm)}

    def _check_yaw_gate(self, params):
        if params['yaw_gate'] is not True or not set(_lazy("rescue_skills").YAW_GATES) & set(_lazy("rescue_skills").config(self.runtime.cfg)['primitives']):
            raise ValueError(f'yaw_gate belongs to {list(_lazy("rescue_skills").YAW_GATES)}')

    def _exact_eef(self):
        """The measured poses as they are, not the packet's rounded view: yaw_gate_place's landing was validated on these."""
        measured = self.runtime.method.space.review_state(self.runtime.observation['state'])
        return {arm: {'position': [float(v) for v in measured[arm + '_ee_pose'][:3]],
                      'quaternion_wxyz': [float(v) for v in measured[arm + '_ee_pose'][3:7]]} for arm in self.brain.arms}

    def _decision(self, rpc, packet):
        """The eef decision of one primitive, through the same validation as a teacher's; ValueError moves nothing."""
        runtime, limits = self.runtime, self.runtime.method.limits
        params, arms = rpc['params'], self.brain.arms
        target = {arm: self._measured(packet, arm) for arm in arms}
        if rpc['method'] in SKILL_MOTIONS and 'yaw_gate' in params:
            self._check_yaw_gate(params)
            params = {key: value for key, value in params.items() if key != 'yaw_gate'}
            for arm, pose in self._exact_eef().items():
                target[arm].update(pose)
        if rpc['method'] == 'eef_target':
            if set(params) != {'arm', 'pose', 'gripper'}:
                raise ValueError('eef_target takes arm, pose and gripper')
            arm = params['arm']
            if arm not in arms:
                raise ValueError(f'arm must be one of {list(arms)}')
            if params['gripper'] not in GRIPPERS:
                raise ValueError(f'gripper must be one of {list(GRIPPERS)}')
            position, quaternion = self._pose(params['pose'])
            initial = self.initial_eef[arm]
            distance = float(np.linalg.norm(np.asarray(position, dtype=float) - np.asarray(initial['position'])))
            if distance > limits['correction_max_translation_m'] + 1e-9:
                raise ValueError(f'target is {distance:.3f} m from the cell start; the envelope does not renew')
            turned = angle_between(initial['quaternion_wxyz'], quaternion)
            if turned > limits['correction_max_rotation_rad'] + 1e-9:
                raise ValueError(f'target turns {turned:.3f} rad from the cell start; the envelope does not renew')
            target[arm].update(position=position, quaternion_wxyz=quaternion)
            if params['gripper'] != 'keep':
                target[arm]['gripper_closed'] = params['gripper'] == 'closed'
            steps, what = 1, 'one eef_target row'
        elif rpc['method'] == 'hold':
            if set(params) != {'steps'}:
                raise ValueError('hold takes n')
            steps, what = params['steps'], 'hold rows'
            if type(steps) is not int or not 1 <= steps <= limits['correction_max_steps']:
                raise ValueError(f"hold takes 1..{limits['correction_max_steps']} rows")
        elif rpc['method'] in SKILL_MOTIONS:
            # review.rescue_skills: the limits are measured from this packet's pose (validate_teacher_response's own check).
            steps, what = self._skill_motion(rpc['method'], params, target, arms, limits, packet)
        else:
            raise ValueError('no other motion primitive exists')
        if self.used_rows + steps > self.row_budget:
            raise ValueError(f'the cell has {self.row_budget - self.used_rows} of its {self.row_budget} rows left')
        assessment = self._stamp(packet)
        decision = validate_teacher_response(
            {'request_id': packet['request_id'], 'mode': 'eef', 'steps': steps, 'target': target,
             'reason': f"Rescue cell {self.cell_id}: {what}.", 'assessment': assessment}, packet, limits,
            final_home_steps=runtime.final_home_steps, arms=arms, gripper=self.brain.gripper)
        return decision, assessment

    @staticmethod
    def guard_exempt(rpc):
        """The guard rules a primitive's step is not held to: its steps are bounded by its row limit and the bounds rule,
        and the hand-back rule would cut it after 3 rows. yaw_gate_place's own rows (validated by _decision) also pass
        wrist_turn, since its validated turn is about 158 degrees: L3/skill-merge.md."""
        if rpc['method'] not in SKILL_MOTIONS:
            return ()
        return ('handback', 'wrist_turn') if 'yaw_gate' in rpc['params'] else ('handback',)

    @staticmethod
    def grip_command(rpc, ledger):
        """What ReviewMethod.rows commands instead of the boolean's opening while this primitive's rows are built:
        skill_opening's tightened grip, and for yaw_gate_place every kept gripper at its ledger value, as it was validated
        (the boolean makes 0.998 into 1.0). Neither the model's tool nor the Kernel's intent has an opening, and neither changes."""
        params = rpc['params']
        grips = {arm: float(value) for arm, value in ledger.items()} if 'yaw_gate' in params else {}
        if rpc['method'] == 'skill_opening':
            grips[params['arm']] = float(params['command'])
        elif rpc['method'] == 'skill_eef2':
            for arm, pose in params['targets'].items():
                if pose.get('gripper') not in (None, 'keep'):
                    grips.pop(arm, None)
        elif params.get('gripper') not in (None, 'keep'):
            grips.pop(params.get('arm'), None)
        return grips or None

    def _skill_motion(self, method, params, target, arms, limits, packet):
        steps = params.get('steps')
        if type(steps) is not int or not 1 <= steps <= limits['correction_max_steps']:
            raise ValueError(f"a skill step takes 1..{limits['correction_max_steps']} rows")
        if method == 'skill_opening':
            if set(params) != {'arm', 'command', 'steps'}:
                raise ValueError('skill_opening takes arm, command and steps')
            arm, command = params['arm'], params['command']
            if arm not in arms:
                raise ValueError(f'arm must be one of {list(arms)}')
            grip = round(float(packet['current_eef'][arm]['gripper_command']), 3)
            # As review.guard.hold_grip: a command may tighten a grip the arm holds, never loosen it or start one.
            if type(command) not in (int, float) or not math.isfinite(command) or grip > HOLD_MAX or not 0 <= command <= 1:
                raise ValueError(f'an opening command tightens a grip: in 0..1, on a current {grip} of at most {HOLD_MAX}')
            if grip <= command:
                raise TightEnough(grip)
            return steps, 'skill tighten rows'
        if method == 'skill_eef2':
            targets = params.get('targets')
            if set(params) != {'targets', 'steps'} or not isinstance(targets, dict) or not targets or set(targets) - set(arms):
                raise ValueError(f'skill_eef2 takes targets ({{arm: position, quaternion_wxyz, gripper}} for arms of {list(arms)}) and steps')
            for arm, pose in targets.items():
                if not isinstance(pose, dict) or set(pose) != {'position', 'quaternion_wxyz', 'gripper'}:
                    raise ValueError('a skill_eef2 target takes position, quaternion_wxyz and gripper')
                if pose['gripper'] not in GRIPPERS:
                    raise ValueError(f'gripper must be one of {list(GRIPPERS)}')
                position, quaternion = self._pose({'position': pose['position'], 'quaternion_wxyz': pose['quaternion_wxyz']})
                target[arm].update(position=position, quaternion_wxyz=quaternion)
                if pose['gripper'] != 'keep':
                    target[arm]['gripper_closed'] = pose['gripper'] == 'closed'
            return steps, 'skill rows, both arms'
        if method == 'skill_eef':
            if set(params) != {'arm', 'position', 'quaternion_wxyz', 'gripper', 'steps'}:
                raise ValueError('skill_eef takes arm, position, quaternion_wxyz, gripper and steps')
            position, quaternion = self._pose({'position': params['position'],
                                               'quaternion_wxyz': params['quaternion_wxyz']})
            arm, gripper = params['arm'], params['gripper']
            if arm not in arms:
                raise ValueError(f'arm must be one of {list(arms)}')
            target[arm].update(position=position, quaternion_wxyz=quaternion)
        else:
            if set(params) != {'steps', 'gripper', 'arm'}:
                raise ValueError('skill_hold takes steps, gripper and arm')
            arm, gripper = params['arm'], params['gripper']
            if gripper is None:
                return steps, 'skill hold rows'
            if arm not in arms:
                raise ValueError(f'arm must be one of {list(arms)}')
        if gripper not in GRIPPERS:
            raise ValueError(f'gripper must be one of {list(GRIPPERS)}')
        if gripper != 'keep':
            target[arm]['gripper_closed'] = gripper == 'closed'
        return steps, 'skill rows'

    def _truth_reply(self, message, packet):
        """``api.truth()``: the post-step read of the last acknowledged row (review.rescue_skills)."""
        truth = self.runtime.sim_truth_latest
        if message['params'] != {}:
            self._reject(message, packet, 'truth takes no arguments', 'ValueError')
        elif not truth or 'error' in truth:
            self._reject(message, packet, 'no simulator truth has arrived', 'RuntimeError')
        else:
            arms = truth.get('arms') or {}
            # v2: the tool centre per arm, as takeover.truth shows it (L3K r4: a program read truth['tcp'] and died)
            tcp = {arm: _lazy("tool_center")(arms[arm]) for arm in arms if arms[arm].get('pos')}
            takeover = getattr(self.runtime, 'takeover_program', None)
            locked = sorted(takeover.locked) if takeover is not None else []
            self.cells.reply(message, plain({**truth, 'tcp': tcp, 'locked': locked}))

    async def _locate_reply(self, message, packet):
        """``api.locate``: the provider of ``review.rescue_skills.locate``, one per attempt. The worker gets the reading and no more;
        what the stub knows about its own error stays in the host's record."""
        runtime, truth = self.runtime, self.runtime.sim_truth_latest
        perception = (_lazy("rescue_skills").config(runtime.cfg).get('locate') or {}).get('provider') == 'perception'
        if (not truth or 'error' in truth) and not perception:  # the stubs draw from the truth; the service sees only the observation
            self._reject(message, packet, 'no simulator truth has arrived', 'RuntimeError')
            return
        if getattr(runtime, 'rescue_locator', None) is None:
            runtime.rescue_locator = _lazy("rescue_locate").make(_lazy("rescue_skills").config(runtime.cfg)['locate'])
        frame = {'truth': truth, 'eef': self.state(packet)['eef'], 'step': runtime.gate.step,
                 # H-PT-g: the perception provider reads the current projected public observation; the stubs ignore it
                 'observation': getattr(runtime, 'observation', None), 'attempt': str(getattr(runtime, 'output', '') or '')}
        try:
            reply, record = await asyncio.to_thread(_lazy("rescue_locate").serve, runtime.rescue_locator, message['params'], frame)  # a service call takes seconds
        except (ValueError, KeyError) as exc:
            self._reject(message, packet, f'locate: {exc}', 'ValueError')
            return
        if record is not None:
            runtime.emit('rescue_skill_locate', {'cell_id': self.cell_id, 'request_id': packet['request_id'], **record})
        self.cells.reply(message, plain(reply))

    def _record_skill(self, message, packet):
        """One regrasp/box_approach call's record: what skill_call and skill_check are at fc4303cb."""
        params = message['params']
        kind = {'call': 'rescue_skill_call', 'check': 'rescue_skill_check'}.get(params.get('event'))
        if kind is None:
            self._reject(message, packet, 'unknown skill record', 'ValueError')
            return
        self.runtime.emit(kind, {'cell_id': self.cell_id, 'request_id': packet['request_id'],
                                 'native_step': self.runtime.gate.step, **params})
        takeover = getattr(self.runtime, 'takeover_program', None)
        if takeover is not None and kind == 'rescue_skill_check':
            takeover.on_skill_check(params)
        self.cells.reply(message, {'recorded': True})

    def _memo_reply(self, message, packet):
        """The episode's skill memo: what one program's skill measured, for a later program's skill (rescue_pour.MEMO_KEY: the grasp
        bottle_acquire_obs made). It lives on the review state, so it ends with the episode; never anything read from the simulator."""
        params = message['params']
        if params.get('key') not in _lazy("rescue_skills").MEMO_KEYS or set(params) - {'key', 'value'} or ('value' in params and not isinstance(params['value'], dict)):
            self._reject(message, packet, 'skill_memo takes a known key and, to store, a mapping', 'ValueError')
            return
        memo = vars(self.runtime.review).setdefault('skill_memo', {})
        if 'value' in params:  # stamped with the program and row it came from, so a later skill can tell whether OpenWAM ran in between
            memo[params['key']] = {**params['value'], 'cell_id': self.cell_id, 'native_step': self.runtime.gate.step}
            self.runtime.emit('rescue_skill_memo', {'cell_id': self.cell_id, 'request_id': packet['request_id'], 'native_step': self.runtime.gate.step,
                                                    'key': params['key'], 'value': params['value']})
        self.cells.reply(message, {'value': memo.get(params['key']), 'cell_id': self.cell_id})

    def _tight_enough(self, rpc, packet):
        """A grip at or tighter than skill_opening's command: a known zero, nothing proposed, and the worker goes on."""
        step = self.runtime.gate.step
        entry = {'sequence': rpc['sequence'], 'method': rpc['method'], 'params': rpc['params'], 'status': 'tight_enough', 'executed_rows': 0,
                 'pre_observation_id': packet['observation_id'], 'native_step': step}
        self.primitives.append(entry)
        self.runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
        self.cells.reply(rpc, {'status': 'known_receipt', 'executed_rows': 0, 'native_step': step, 'state': self.state(packet),
                               'physical_effect_verified': False})

    def _reject(self, rpc, packet, reason, error_type):
        entry = {'sequence': rpc['sequence'], 'method': rpc['method'], 'params': rpc['params'], 'status': 'refused',
                 'error_type': error_type, 'reason': str(reason)[:MAX_MESSAGE], 'executed_rows': 0,
                 'pre_observation_id': packet['observation_id'], 'native_step': self.runtime.gate.step}
        self.primitives.append(entry)
        self.runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
        self.cells.reply(rpc, {'error_type': error_type, 'reason': str(reason)[:MAX_MESSAGE], 'executed_rows': 0}, ok=False)

    async def _motion(self, ctx, rpc, packet):
        """'motion' when rows ran; None when the primitive moved nothing and the worker goes on."""
        brain, runtime, state = self.brain, self.runtime, self.runtime.review
        try:
            decision, assessment = self._decision(rpc, packet)
        except TightEnough:
            self._tight_enough(rpc, packet)
            return None
        except (ValueError, TypeError, KeyError) as exc:
            self._reject(rpc, packet, exc, type(exc).__name__)
            return None
        refusal = runtime.review_guard_refusal(packet, decision, assessment, (*self.exempt, *self.guard_exempt(rpc)))
        if refusal is not None:
            self._reject(rpc, packet, refusal, 'review_guard')
            return None
        brain.task_proposal_result = None
        step = runtime.gate.step
        entry = {'sequence': rpc['sequence'], 'method': rpc['method'], 'params': rpc['params'], 'status': 'proposed',
                 'requested_rows': decision['steps'], 'request_id': packet['request_id'],
                 'pre_observation_id': packet['observation_id'], 'candidate_id': packet['candidate_id'],
                 'native_step': step, 'target': decision['target']}
        self.primitives.append(entry)
        runtime.method.grip_command = self.grip_command(rpc, runtime.method.gripper_commands)
        try:
            refusal = await brain._propose(ctx, packet, decision, assessment)
        except BaseException:
            entry['status'] = 'unknown'
            runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
            self.end('unknown', reason='primitive_result_unknown')
            raise
        finally:
            runtime.method.grip_command = None
        outcome = brain.task_proposal_result
        previous = state.previous or {}
        if refusal is None and isinstance(outcome, dict) and outcome.get('outcome') == 'executed':
            executed = previous.get('executed_steps') if previous.get('decision') == packet['decision'] else None
            if type(executed) is not int or not 0 < executed <= decision['steps']:
                entry['status'] = 'unknown'
                runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
                raise Unknown('the receipt of the primitive is not readable')
            self.used_rows += executed
            entry.update(status='executed', executed_rows=executed, end_step=runtime.gate.step)
            runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
            if getattr(runtime, 'rescue_auto', None) is not None:
                runtime.rescue_auto.after_primitive(self, entry)  # L3: the truth beside the target
            if executed != decision['steps'] or runtime.gate.stopped:
                self.end('expired', reason='terminal_known_prefix')
                return 'motion'
            self.awaiting = (rpc, entry)
            return 'motion'
        if outcome is None and refusal is None:
            # The packet closed before anything was proposed for it.
            entry.update(status='not_proposed', executed_rows=0)
            runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
            self.end('expired', reason='decision_closed')
            return 'closed'
        if refusal is not None and not runtime.gate.stopped and runtime.gate.step == step:
            # Refused at admission: a known zero. The worker gets it as an ordinary exception.
            self.primitives.pop()
            self._reject(rpc, packet, refusal, 'oeh_admission_refused')
            return None
        entry['status'] = 'unknown'
        runtime.emit('rescue_cell_primitive', {'cell_id': self.cell_id, **entry})
        raise Unknown('the primitive was not confirmed; it is not replayed')

    async def run_turn(self, ctx, packet):
        """At most one primitive on this fresh packet. 'motion': the packet is consumed. 'ended': it is the model's."""
        state = self.runtime.review
        self.request_at, self.last_eef = packet['request_id'], packet['current_eef']
        self.at_decision = packet['decision']
        if self.progress is not None:
            self.progress.turn()
        state.waiting.add(packet['request_id'])  # a cell computing on this packet is not a late teacher
        try:
            return await self._run_turn(ctx, packet)
        except Unknown as exc:
            self.end('unknown', reason=str(exc))
            return 'ended'
        except (WorkerExited, RuntimeError, OSError, ValueError) as exc:
            # The worker died, or broke its protocol. Only the host decides what that means for the rows.
            await state.wait_window(packet['request_id'])
            if self._boundary_known():
                process = getattr(self.cells, 'process', None)
                self.end('error', error_type='WorkerResourceOrChannelExit',
                         reason=f'{type(exc).__name__}; worker exit code {getattr(process, "exitcode", None)}')
            else:
                self.end('unknown', reason='worker_exit_with_unknown_native_delivery')
            return 'ended'
        finally:
            state.waiting.discard(packet['request_id'])

    async def _run_turn(self, ctx, packet):
        await self.runtime.review.wait_window(packet['request_id'])  # the settled view: no harness hold in flight
        why = self._expired(packet)
        if why is not None:
            self.end('expired', reason=why)
            return 'ended'
        self._settle(packet)
        deadline = time.monotonic() + WORKER_SECONDS
        while True:
            why = self._expired(packet)
            if why is not None:
                self.end('expired', reason=why)
                return 'ended'
            message = self.cells.poll()
            if message is None:
                if time.monotonic() >= deadline:
                    raise WorkerExited('the worker sent nothing within its bound')
                await asyncio.sleep(.01)
                continue
            if message['kind'] == 'result':
                self.end(message['status'], error_type=message['error_type'], value=message['value'],
                         output=message['output'], reason=message.get('error'))
                return 'ended'
            if message['method'] == 'state':
                try:
                    exact = message['params'] == {'yaw_gate': True}
                    if exact:
                        self._check_yaw_gate(message['params'])
                    elif message['params'] != {}:
                        raise ValueError('state takes no arguments')
                except ValueError as exc:
                    self._reject(message, packet, str(exc), 'ValueError')
                else:
                    self.cells.reply(message, self.state(packet, exact))
                continue
            if message['method'] in ('truth', 'poses'):  # 'poses' is what a skill reads: review.rescue_skills.pose_provider
                self._truth_reply(message, packet)
                continue
            if message['method'] == 'skill_record':
                self._record_skill(message, packet)
                continue
            if message['method'] == 'skill_memo':
                self._memo_reply(message, packet)
                continue
            if message['method'] == 'skill_locate':
                await self._locate_reply(message, packet)
                deadline = time.monotonic() + WORKER_SECONDS
                continue
            if message['method'] == 'locate':
                await review_progress.answer_locate(self, message, packet)
                deadline = time.monotonic() + WORKER_SECONDS
                continue
            status = await self._motion(ctx, message, packet)
            if status == 'motion':
                return 'motion'
            if status == 'closed':
                return 'ended'
            state = self.runtime.review
            state.waiting.add(packet['request_id'])  # _propose discarded it
            deadline = time.monotonic() + WORKER_SECONDS
