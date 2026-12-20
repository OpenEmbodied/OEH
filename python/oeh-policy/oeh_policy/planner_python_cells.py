"""Opt-in persistent Python computation inside the existing planner owner.

This module owns no episode, model, Native transport or Memory facts. A real
delivered primary action starts a cell. Typed derived primitives consume the
same Gate/receipt/Native budgets and need a fresh committed observation each.
Python restrictions and rlimits are not an OS security sandbox.
"""
from __future__ import annotations

import asyncio
import copy
import json

PROTOCOL = 'oeh.planner-python-cell.v1'


def result_projection(summary):
    """Bounded returned data, never Python source/compiled rows/authority."""
    result = copy.deepcopy(summary)
    if len(json.dumps(result.get('value'), ensure_ascii=True).encode()) > 2048:
        result['value'] = None
        result['value_status'] = 'omitted_from_context_size_bound; full result in host audit'
    if len(result.get('output', '')) > 1024:
        result['output'] = result['output'][:1024]
        result['output_truncated'] = True
    return result


def queue_result(brain, summary, packet):
    # Ordinary returned data, not unresolved error/repair feedback. Temporal
    # identity survives resets, but no worker/source code capability does.
    value = result_projection(summary)
    value.update(context_epoch=brain.context_controller.generation,
                 native_step=brain.runtime.gate.step, sim_time_s=packet['sim_time_s'],
                 scope='dated computation result/known command receipts; not current physical/task truth')
    brain.context_controller.replies.append(({'python_cell_result': value}, []))


def enabled(cfg):
    return cfg.get('review', {}).get('planner_python_cells', False) is True


def wam_default(cfg):
    # exp/flywheel-rescue (c), user decision 2026-10-29: OpenWAM leads, a cell only rescues.
    return cfg.get('review', {}).get('planner_wam_default', False) is True


def max_rows(cfg):
    # Absent = the cap4 proof; the key never appears in a default configuration.
    return cfg.get('review', {}).get('planner_python_cell_rows', 4)


def validate_config(cfg):
    value = cfg.get('review', {}).get('planner_python_cells', False)
    if type(value) is not bool:
        raise ValueError('review.planner_python_cells must be boolean')
    lead = cfg.get('review', {}).get('planner_wam_default', False)
    if type(lead) is not bool:
        raise ValueError('review.planner_wam_default must be boolean')
    if lead and (cfg.get('mode') != 'planner' or not value):
        raise ValueError('review.planner_wam_default needs planner mode with review.planner_python_cells')
    rows = cfg.get('review', {}).get('planner_python_cell_rows')
    if rows is not None:
        from .code_execution.planner_cell_owner import CAP4_ROWS, LONG_ROWS_CEILING
        if not value:
            raise ValueError('review.planner_python_cell_rows requires review.planner_python_cells')
        if type(rows) is not int or not CAP4_ROWS <= rows <= LONG_ROWS_CEILING:
            raise ValueError('review.planner_python_cell_rows must be an integer in 4..32')
    if not value:
        return
    import sys
    if sys.platform != 'linux':
        raise ValueError('Python-cell v1 requires the tested Linux worker resource limits')
    from .context.config import reset_settings
    from .memory.task_tree import policy_name
    teacher = cfg.get('review', {}).get('teacher', {})
    reset = reset_settings(teacher)
    if (cfg.get('mode') != 'planner' or cfg.get('benchmark', 'robodojo') != 'robodojo'
            or not cfg.get('stmem') or policy_name(cfg.get('semmem')) != 'hierarchical-policy'
            or cfg['review'].get('planner_code') is not True
            or not cfg['review'].get('idle_wait') or teacher.get('channel', 'python') != 'python'
            or not reset or reset.get('strategy') != 'stage-reset-v1'):
        raise ValueError('Python cells require RoboDojo Python planner/STMem/TaskTree/code/WAIT/staged Context')


def action_schema(cfg=None):
    from .code_execution.planner_cell_owner import cell_action_schema
    return cell_action_schema() if cfg is None else cell_action_schema(max_rows(cfg))


def validate_action(runtime, action, envelope):
    if not enabled(runtime.cfg):
        raise ValueError('planner Python cells are disabled')
    if (not isinstance(action, dict) or set(action) != {'kind', 'cell_id', 'code', 'row_budget'}
            or action.get('kind') != 'python_cell'):
        raise ValueError('exact Python-cell action fields required')
    if not isinstance(action['cell_id'], str) or not 1 <= len(action['cell_id']) <= 128:
        raise ValueError('bounded explicit cell_id required')
    rows = max_rows(runtime.cfg)
    if type(action['row_budget']) is not int or not 0 <= action['row_budget'] <= rows:
        raise ValueError('Python-cell v1 total row budget is 0..4' if rows == 4
                         else 'Python-cell total row budget is 0..'+str(rows))
    if envelope.get('after_action', []) != []:
        raise ValueError('Python-cell v1 has no after_action; use a later primary action')
    controller = getattr(getattr(runtime, 'teacher', None), 'context_controller', None)
    if controller is not None and any(row['payload'].get('cell_id') == action['cell_id']
            for row in controller.stage_records.read(kind='python_cell_authorized')):
        raise ValueError('cell_id was already durably consumed; submit a new explicit cell ID')
    from .code_execution.planner_cells import validate_source
    from .perception.public_locate import enabled as locate_enabled
    if locate_enabled(runtime.cfg):
        from .code_execution.planner_cells import LOCATE_METHODS
        validate_source(action['code'], LOCATE_METHODS)
    else:
        validate_source(action['code'])


def known_boundary(owner, *, authorization=None):
    """Physical proof only; no claim that a commanded pose/task was achieved."""
    r = owner.runtime
    a = owner.authorization if authorization is None else authorization
    if a is None:
        return (r.gate.pending is None and getattr(r.gate, 'inflight', None) is None
                and r.executing is None and r.observed_step == r.gate.step)
    if (r.gate.pending is not None or getattr(r.gate, 'inflight', None) is not None
            or r.executing is not None or r.observed_step != r.gate.step
            or r.gate.step != a['source']['native_step']+owner.used_rows):
        return False
    tickets = [e['payload'] for e in r.events if e['kind'] == 'native_action_authorized'
               and e['payload']['step'] >= a['source']['native_step']]
    receipts = {e['payload']['trace_id']: e['payload'] for e in r.events if e['kind'] == 'oeh_receipt'}
    executed = {e['payload']['trace_id']: e['payload'] for e in r.events if e['kind'] == 'action_executed'}
    return len(tickets) == owner.used_rows and all(t['trace_id'] in receipts and t['trace_id'] in executed
        and receipts[t['trace_id']]['executed_action_sha256'] == t['action_sha256']
        and executed[t['trace_id']]['sha256'] == t['action_sha256'] for t in tickets)


def retire(brain, reason, *, require_known=False):
    owner = getattr(brain, '_planner_cell_owner', None)
    if owner is None or owner.closed:
        return
    if require_known and not known_boundary(owner):
        owner.close('retirement_with_unknown_native_delivery')
        raise RuntimeError('Python-cell retirement cannot certify physical delivery')
    owner.close(reason)


def _owner(brain):
    owner = getattr(brain, '_planner_cell_owner', None)
    if owner is None or owner.closed:
        from .code_execution.planner_cell_owner import CellConfig, PlannerCellOwner
        from .perception.public_locate import enabled as locate_enabled
        index = getattr(brain, '_planner_cell_namespace_count', 0)+1
        directory = brain.runtime.output/'python-cells'/('namespace-'+str(index))
        owner = PlannerCellOwner(brain, directory,
            config=CellConfig(enabled=True, max_cell_rows=max_rows(brain.runtime.cfg),
                              long_cells=max_rows(brain.runtime.cfg) != 4,
                              locate=locate_enabled(brain.runtime.cfg)))
        brain._planner_cell_owner = owner
        brain._planner_cell_namespace_count = index
    return owner


async def dispatch_derived(controller, brain, envelope, packet, call_id, owner):
    """Explicit derived authority, never a fabricated provider response/call."""
    if (not enabled(brain.runtime.cfg) or owner is not getattr(brain, '_planner_cell_owner', None)
            or owner.brain is not brain or owner.closed or not controller.staged
            or controller.broken or controller.awaiting_delivery or controller.stage_submission is not None):
        raise ValueError('no active Context-owned Python-cell authority')
    a = owner._current(packet)
    rpc = owner.cells.pending
    if (not rpc or rpc['cell_id'] != a['cell_id']
            or call_id != a['cell_id']+':primitive:'+str(rpc['sequence'])
            or envelope.get('task_binding') != a['source']['task_binding']
            or any(envelope.get(k) is not None for k in ('memory_update', 'stmem_working_set', 'semmem_update'))
            or envelope.get('memory_query') != [] or envelope.get('after_action') != []):
        raise ValueError('derived primitive differs from the current typed cell request')
    origins = controller.stage_records.read(kind='python_cell_authorized', call_id=a['origin_call_id'])
    if len(origins) != 1 or origins[0]['payload']['code_sha256'] != a['code_sha256']:
        raise ValueError('cell origin is not a unique delivered authorization')
    controller.stage_log('python_cell_derived_authority', {
        'origin_call_id': a['origin_call_id'], 'cell_id': a['cell_id'],
        'code_sha256': a['code_sha256'], 'native_step': brain.runtime.gate.step,
        'observation_id': packet['observation_id'], 'task_binding': copy.deepcopy(envelope['task_binding']),
        'scope': 'derived typed command; not a provider delivery'}, packet, call_id)
    from .context.action_executor import dispatch
    return await dispatch(controller, brain, envelope, packet, call_id, {'count': 0}, 0)


async def _run(brain, ctx, packet, owner):
    # Source validation can retire/clear live authority before raising. Retain
    # its audit identity locally for the physical prefix proof, never as a new
    # executable capability or a shortcut to a fresh source.
    authorization = copy.deepcopy(owner.authorization)
    try:
        return await owner.run_turn(ctx, packet)
    except asyncio.CancelledError:
        owner.close('teacher_turn_cancelled')
        raise
    except (ValueError, TypeError, KeyError) as exc:
        # A pre-admission cell/guard/source failure at a proved known physical
        # boundary is computation feedback, not an extra episode abort.
        from .contracts import digest
        runtime = brain.runtime
        if (runtime.identity.get('configuration_sha256') != digest(runtime.cfg)
                or runtime.closed or runtime.gate.stopped
                or runtime.review.closed(packet['request_id'])
                or getattr(runtime, 'planner_observation_error', False)
                or getattr(runtime, 'context_recovery_pending', False)):
            owner.close('frozen_runtime_or_observation_boundary_invalid')
            raise RuntimeError('cell cannot continue an invalid frozen runtime/source boundary') from exc
        if not known_boundary(owner, authorization=authorization):
            owner.close('cell_error_with_unknown_native_delivery')
            raise RuntimeError('Python-cell error has unknown physical delivery') from exc
        summary = {'cell_id': (authorization or {}).get('cell_id'), 'status': 'error',
                   'error_type': type(exc).__name__, 'acknowledged_rows': owner.used_rows,
                   'physical_effect_verified': False, 'task_success_verified': False}
        owner.journal('result', summary, packet, (authorization or {}).get('origin_call_id'))
        owner.close('known_boundary_cell_error')
        queue_result(brain, summary, packet)
        return 'completed'


async def continue_active(brain, ctx, packet):
    owner = getattr(brain, '_planner_cell_owner', None)
    if owner is None or owner.closed or owner.authorization is None:
        return False
    status = await _run(brain, ctx, packet, owner)
    return status != 'completed'


async def start(brain, ctx, packet, action, binding, call_id):
    validate_action(brain.runtime, action, {'after_action': []})
    owner = _owner(brain)
    # Retire stale computation state before starting a new explicit action.
    # No opaque variables can survive a changed leaf/epoch/config authority.
    if owner.namespace_identity is not None:
        try:
            _, identity = owner._binding_source(packet, binding)
        except BaseException:
            retire(brain, 'new_cell_source_unavailable', require_known=True)
            raise
        if identity != owner.namespace_identity:
            retire(brain, 'new_cell_source_scope_changed', require_known=True)
            owner = _owner(brain)
    owner.begin(cell_id=action['cell_id'], code=action['code'], row_budget=action['row_budget'],
                origin_call_id=call_id, packet=packet, binding=binding)
    from .flywheel_refs import enabled as refs_enabled
    if refs_enabled(brain.runtime.cfg):
        from .flywheel_refs import record_cell
        record_cell(brain.runtime, action['cell_id'], action['code'])
    return await _run(brain, ctx, packet, owner)
