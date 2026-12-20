"""Primary-supplied bounded EEF IR. Pure compile; one existing motion owner.

No Python execution, model client, robot handle, inference or Memory mutation is
available to the compiler. Runtime owns snapshot/admission/receipts; a program
is a command proposal, never a physical success claim or new execution budget.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

PROTOCOL = 'oeh.planner-code.v1'
IR_SCHEMA = 'oeh.eef-ir.v1'
ARMS = ('left', 'right')
COMPILER = 'bounded-eef-sequence.v1'


class StaleCodeArtifact(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def enabled(cfg):
    return cfg.get('review', {}).get('planner_code', False) is True


def validate_config(cfg):
    flag = cfg.get('review', {}).get('planner_code', False)
    if type(flag) is not bool:
        raise ValueError('review.planner_code must be boolean')
    if flag and (cfg.get('mode') != 'planner' or cfg.get('benchmark', 'robodojo') != 'robodojo'
                 or not cfg.get('stmem') or cfg.get('review', {}).get('teacher', {}).get('channel', 'python') != 'python'):
        raise ValueError('planner_code requires RoboDojo Python planner with STMem')


def cap(limits):
    return min(4, limits['correction_max_steps'])


def program_schema(limits):
    vector = lambda size: {'type': 'array', 'minItems': size, 'maxItems': size, 'items': {'type': 'number'}}
    return {'type': 'object', 'additionalProperties': False, 'properties': {
        'schema': {'type': 'string', 'enum': [IR_SCHEMA]},
        'allowed_arms': {'type': 'array', 'minItems': 1, 'maxItems': 2,
                         'items': {'type': 'string', 'enum': list(ARMS)}},
        'commands': {'type': 'array', 'minItems': 1, 'maxItems': 4, 'items': {
            'type': 'object', 'additionalProperties': False, 'properties': {
                'kind': {'type': 'string', 'enum': ['eef_target']},
                'arm': {'type': 'string', 'enum': list(ARMS)},
                'steps': {'type': 'integer', 'minimum': 1, 'maximum': cap(limits)},
                'target': {'type': 'object', 'additionalProperties': False, 'properties': {
                    'position': vector(3), 'quaternion_wxyz': vector(4),
                    'gripper': {'type': 'string', 'enum': ['keep', 'open', 'closed']}},
                    'required': ['position', 'quaternion_wxyz', 'gripper']}},
            'required': ['kind', 'arm', 'steps', 'target']}},
        **{key: {'type': 'array', 'maxItems': 8, 'items': {'type': 'string', 'minLength': 1, 'maxLength': 400}}
           for key in ('evidence_refs', 'assumptions')}},
        'required': ['schema', 'allowed_arms', 'commands', 'evidence_refs', 'assumptions']}


def action_schema(limits, assessment):
    return {'type': 'object', 'additionalProperties': False, 'properties': {
        'request_id': {'type': 'string', 'minLength': 1},
        'mode': {'type': 'string', 'enum': ['code']},
        'steps': {'type': 'integer', 'minimum': 1, 'maximum': cap(limits)},
        'reason': {'type': 'string', 'minLength': 1, 'maxLength': 1000},
        'candidate_id': {'type': 'null'}, 'assessment': copy.deepcopy(assessment),
        'program': program_schema(limits)},
        'required': ['request_id', 'mode', 'steps', 'reason', 'candidate_id', 'assessment', 'program']}


def validate_program(program, steps, limits):
    if (not isinstance(program, dict) or set(program) != {'schema', 'allowed_arms', 'commands', 'evidence_refs', 'assumptions'}
            or program['schema'] != IR_SCHEMA):
        raise ValueError('Exact versioned bounded EEF IR required; no Python, files, calls or hidden operations')
    allowed = program['allowed_arms']
    if (not isinstance(allowed, list) or not 1 <= len(allowed) <= 2
            or any(type(a) is not str or a not in ARMS for a in allowed) or len(set(allowed)) != len(allowed)):
        raise ValueError('Explicit distinct allowed arms required')
    if type(steps) is not int or not 1 <= steps <= cap(limits):
        raise ValueError('Code total steps exceeds frozen correction/native-row cap')
    commands = program['commands']
    if not isinstance(commands, list) or not 1 <= len(commands) <= 4:
        raise ValueError('Code requires one to four explicit EEF segments')
    count = 0
    for command in commands:
        if (not isinstance(command, dict) or set(command) != {'kind', 'arm', 'steps', 'target'}
                or command['kind'] != 'eef_target' or command['arm'] not in allowed):
            raise ValueError('Only eef_target on a declared arm is supported')
        if type(command['steps']) is not int or not 1 <= command['steps'] <= cap(limits):
            raise ValueError('Positive bounded segment steps required')
        target = command['target']
        if not isinstance(target, dict) or set(target) != {'position', 'quaternion_wxyz', 'gripper'}:
            raise ValueError('Explicit target position/wxyz/gripper required')
        for key, length in (('position', 3), ('quaternion_wxyz', 4)):
            value = target[key]
            if (not isinstance(value, list) or len(value) != length
                    or any(type(x) not in (int, float) or not np.isfinite(x) for x in value)):
                raise ValueError('Finite explicit target vector required')
        if abs(np.linalg.norm(target['quaternion_wxyz']) - 1) > 1e-3:
            raise ValueError('Unit wxyz quaternion required')
        if target['gripper'] not in ('keep', 'open', 'closed'):
            raise ValueError('Gripper must be keep, open or closed')
        count += command['steps']
    if count != steps:
        raise ValueError('Code steps must equal all segment steps; no truncation, padding or unexecuted tail')
    for key in ('evidence_refs', 'assumptions'):
        if (not isinstance(program[key], list) or len(program[key]) > 8
                or any(not isinstance(s, str) or not 1 <= len(s.strip()) <= 400 for s in program[key])):
            raise ValueError('Bounded public evidence references/assumptions required')


def compile_program(program, steps, method, state):
    """Deterministic same-envelope EEF sequence, pure and fully revalidated.

    Targets remain inside the INITIAL measured correction envelope. Segments
    start at the previous EMITTED endpoint, never an unreached requested target.
    A finite conservative tracking-rate sequence handles float32 encoding; the
    actual encoded rows must still satisfy the ORIGINAL admission limits.
    """
    from .contracts import plain
    from .review import _unit, _inside, _between, track, angle_between
    from .active_view import _check_row_rate
    validate_program(program, steps, method.limits)
    if tuple(method.arms) != ARMS or method.gripper is not True:
        raise ValueError('Code v1 supports only RoboDojo dual EEF/gripper actions')
    measured = method.space.review_state(state)
    start = {a: np.array(measured[a+'_ee_pose'], copy=True) for a in ARMS}
    ledger = {a: float(method.gripper_commands[a]) for a in ARMS}
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in ledger.values()):
        raise ValueError('Code requires initialized exact grip command ledger')
    for a in ARMS:
        _, clipped = _inside(start[a], method.bounds(a))
        if clipped:
            raise ValueError('Code cannot silently reconcile a measured arm outside workspace')
    for command in program['commands']:
        a, item = command['arm'], command['target']
        if (np.linalg.norm(np.asarray(item['position']) - start[a][:3]) > method.limits['correction_max_translation_m'] + 1e-9
                or angle_between(start[a][3:], item['quaternion_wxyz']) > method.limits['correction_max_rotation_rad'] + 1e-9):
            raise ValueError('Code target exceeds INITIAL correction envelope')
        _, outside = _inside(np.r_[item['position'], _unit(item['quaternion_wxyz'])], method.bounds(a))
        if outside:
            raise ValueError('Code target outside frozen workspace')
    for rate_scale in (1., 1.-1e-6, 1.-1e-5, 1.-1e-4, .999):
        current = {a: start[a].copy() for a in ARMS}
        grip = copy.deepcopy(ledger)
        rows, reports = [], []
        for command in program['commands']:
            a, count, item = command['arm'], command['steps'], command['target']
            target = {arm: current[arm].copy() for arm in ARMS}
            target[a] = np.r_[item['position'], _unit(item['quaternion_wxyz'])]
            if item['gripper'] == 'open': grip[a] = 1.
            elif item['gripper'] == 'closed': grip[a] = method._closed(None, grip[a])
            targets = [copy.deepcopy(target) for _ in range(count)]
            if method.even_eef:
                targets = [{arm: _between(current[arm], target[arm], (i+1)/count) for arm in ARMS} for i in range(count)]
            segment = track(current, targets, [copy.deepcopy(grip) for _ in range(count)],
                method.limits['row_max_translation_m']*rate_scale,
                method.limits['row_max_rotation_rad']*rate_scale, ARMS)
            for row in segment:
                # No per-command motion/normalization of the idle arm and no
                # float->bool interpretation of a fractional keep command.
                for arm in ARMS:
                    if arm != a: row[arm+'_ee_pose'] = copy.deepcopy(current[arm])
                    row[arm+'_ee_joint_state'] = np.asarray([grip[arm]], dtype=np.float32)
            segment = method.space.native_rows([method.check_row(row) for row in segment], state)
            emitted = method.space.review_rows(segment, state)
            rows.extend(segment)
            current = {arm: np.asarray(emitted[-1][arm+'_ee_pose']).copy() for arm in ARMS}
            reports.append({'arm': a, 'native_rows': count,
                'command_endpoint_reached': bool(np.linalg.norm(current[a][:3]-target[a][:3]) <= 1e-7
                    and angle_between(current[a][3:], target[a][3:]) <= 1e-6)})
        try:
            previous = start
            for row in method.space.review_rows(rows, state):
                previous = _check_row_rate(previous, row, method.limits)
                for a in ARMS:
                    if a not in program['allowed_arms'] and not np.array_equal(np.asarray(row[a+'_ee_pose']), start[a]):
                        raise ValueError('Code changes an unowned arm')
            return rows, {'compiler': COMPILER, 'segments': reports, 'encoding_rate_scale': rate_scale,
                          'scope': 'command_endpoints_not_physical_tracking_or_task_success'}
        except ValueError:
            continue
    raise ValueError('No bounded float32 encoding respects original per-row admission limits')


def limits_identity(method):
    return digest({'limits': method.limits, 'action_limits': method.config['action_limits'],
                   'even_eef': method.even_eef, 'hold_grip': method.hold_grip})


def _source(runtime, packet, binding):
    from .contracts import plain
    from .planner import stamp
    ready = getattr(runtime, 'planner_observation_ready', None)
    if (getattr(runtime, 'closed', False) or runtime.gate.stopped or getattr(runtime.gate, 'pending', None) is not None
            or ready is None or not ready.is_set()
            or getattr(runtime, 'planner_observation_error', False)
            or getattr(runtime, 'context_recovery_pending', False)
            or runtime.observed_step != runtime.gate.step
            or runtime.planner_packet_stamp != stamp(runtime)
            or runtime.review.closed(packet['request_id'])
            or packet.get('native_step') != runtime.gate.step
            or packet.get('observation_id') != runtime.review.observation_id):
        raise StaleCodeArtifact('Code source observation/request is stale, uncommitted, closed or recovering')
    tree = getattr(runtime, 'task_tree', None)
    if tree is not None: tree.check_binding(binding)
    elif binding is not None: raise ValueError('Code binding requires a task tree')
    scene = getattr(runtime.stmem, 'latest_scene', None) or {}
    if not scene or scene['frame_id'] != packet.get('scene_frame', {}).get('frame_id') or scene['sim_time'] != packet['sim_time_s']:
        raise StaleCodeArtifact('Code capture differs from the current host scene')
    controller = getattr(getattr(runtime, 'teacher', None), 'context_controller', None)
    return {'episode_id': runtime.episode_id, 'request_id': packet['request_id'],
        'observation_id': packet['observation_id'], 'candidate_id': packet['candidate_id'],
        'native_step': runtime.gate.step, 'observation_sequence': stamp(runtime)[1],
        'scene_frame_id': scene['frame_id'], 'sim_time_s': packet['sim_time_s'],
        'robot_state_sha256': digest(plain(runtime.observation['state'])),
        'gripper_commands': plain(runtime.method.gripper_commands), 'task_binding': copy.deepcopy(binding),
        'context_epoch': getattr(controller, 'generation', 0), 'limits_sha256': limits_identity(runtime.method)}


def decision(runtime, response, packet, binding):
    from .review import validate_assessment
    from .contracts import plain
    if not enabled(runtime.cfg): raise ValueError('planner_code is disabled')
    if set(response) != set(action_schema(runtime.method.limits, {})['required']) or response.get('mode') != 'code':
        raise ValueError('Exact code action fields required')
    if response['request_id'] != packet['request_id'] or response['candidate_id'] is not None:
        raise ValueError('Code requires current request and candidate_id=null')
    if not isinstance(response['reason'], str) or not 1 <= len(response['reason'].strip()) <= 1000:
        raise ValueError('Code reason must be a nonempty bounded sentence')
    trigger = validate_assessment(response, packet['decision'], first=not packet.get('task_started', False), free='planner_choice')
    source = _source(runtime, packet, binding)
    count = response['steps']
    if type(count) is not int or count > packet['remaining_steps']:
        raise ValueError('Code exceeds remaining Native budget; no implicit truncation')
    rows, report = compile_program(response['program'], count, runtime.method, runtime.observation['state'])
    payload = {'schema': PROTOCOL, 'program': copy.deepcopy(response['program']), 'source': source,
                'steps': count, 'rows': plain(rows), 'compile_report': report}
    # Preserve the exact canonical bytes through Rust JSON RPC. A transported
    # nested float may be parsed/re-emitted one ULP differently; never weaken
    # the artifact hash or silently quantize its frozen command payload.
    encoded = canonical(payload)
    artifact = {'schema': PROTOCOL, 'artifact_id': 'code-'+hashlib.sha256(encoded.encode()).hexdigest(),
                'content_json': encoded}
    directory = runtime.output/'planner-code'; directory.mkdir(parents=True, exist_ok=True)
    path = directory/(artifact['artifact_id']+'.json')
    wire = canonical(artifact)
    if path.exists() and path.read_text(encoding="utf-8") != wire: raise ValueError('Immutable code artifact collision')
    path.write_text(wire, encoding="utf-8")
    result = {'mode': 'code', 'steps': count, 'reason': response['reason'].strip(), 'trigger': trigger,
              'code_artifact': artifact}
    if response['assessment'].get('leaf_boundary') is not None:
        result['leaf_boundary'] = copy.deepcopy(response['assessment']['leaf_boundary'])
    return result


def validate_artifact(artifact):
    required = {'schema', 'artifact_id', 'content_json'}
    if not isinstance(artifact, dict) or set(artifact) != required or artifact['schema'] != PROTOCOL:
        raise ValueError('Exact host-frozen code artifact required')
    encoded = artifact['content_json']
    if not isinstance(encoded, str) or not 1 <= len(encoded) <= 131072:
        raise ValueError('Bounded canonical code artifact bytes required')
    payload = json.loads(encoded)
    if (not isinstance(payload, dict) or set(payload) != {'schema','program','source','steps','rows','compile_report'}
            or payload['schema'] != PROTOCOL or canonical(payload) != encoded):
        raise ValueError('Noncanonical code artifact content')
    if artifact['artifact_id'] != 'code-'+hashlib.sha256(encoded.encode()).hexdigest():
        raise ValueError('Code artifact content hash mismatch')
    return payload


def admit_rows(runtime, params, binding):
    if not enabled(runtime.cfg): raise ValueError('planner_code is disabled')
    artifact = params['code_artifact']; payload = validate_artifact(artifact)
    packet = runtime.review.packet
    if packet is None or _source(runtime, packet, binding) != payload['source']:
        raise StaleCodeArtifact('Code artifact binding changed before actual admission')
    if params['steps'] != payload['steps'] or params['steps'] > runtime.cfg['native_step_limit']-runtime.gate.step:
        raise ValueError('Code steps exceed artifact or remaining Native cap')
    return rows_from_artifact(runtime.method, params, runtime.observation['state'])


def rows_from_artifact(method, params, state):
    """Pure method-level verification; runtime separately checks live identity."""
    from .contracts import plain
    artifact = params['code_artifact']; payload = validate_artifact(artifact)
    if (params['steps'] != payload['steps']
            or digest(plain(state)) != payload['source']['robot_state_sha256']
            or plain(method.gripper_commands) != payload['source']['gripper_commands']
            or limits_identity(method) != payload['source']['limits_sha256']):
        raise StaleCodeArtifact('Code public state, grip ledger, limits or row count changed')
    rows, report = compile_program(payload['program'], payload['steps'], method, state)
    if plain(rows) != payload['rows'] or report != payload['compile_report']:
        raise ValueError('Code recompile differs from immutable proposed rows')
    return rows


def guard_decisions(decision, packet):
    """Apply every existing EEF target guard to every program waypoint."""
    payload = validate_artifact(decision['code_artifact'])
    pose = copy.deepcopy(packet['current_eef'])
    result = []
    for command in payload['program']['commands']:
        arm, target = command['arm'], command['target']
        pose[arm] = {**pose[arm], 'position': target['position'], 'quaternion_wxyz': target['quaternion_wxyz']}
        result.append({**decision, 'mode': 'eef', 'steps': command['steps'],
            'target': {a: {'position': pose[a]['position'], 'quaternion_wxyz': pose[a]['quaternion_wxyz'],
                           'gripper_closed': False} for a in ARMS}})
    return result
