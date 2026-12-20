"""Isolated typed bridge: Python computation → EXISTING planner/Kernel owner.

The enabled planner hook calls begin only for an actually delivered primary
cell action, then run_turn on each fresh packet before asking another model.
Importing this module never starts a worker or grants action authority.
"""
from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
import json
import os
import time

import numpy as np

from .planner_cells import LOCATE_METHODS, METHODS, PlannerCells, PROTOCOL, WorkerExited

# Longer cells (DESIGN_DELTA.md "Proposed longer-cell corridor/budget"): the
# configured total may exceed the cap4 proof up to this explicit ceiling. The
# corridor stays the INITIAL correction envelope and every primitive keeps the
# per-command cap; only the reserved total and its duration grow.
CAP4_ROWS = 4
LONG_ROWS_CEILING = 32
LONG_FEATURE = 'oeh.planner-python-cell.long-v1'


@dataclass(frozen=True)
class CellConfig:
    enabled: bool = False
    max_cell_rows: int = 4
    max_line_events: int = 10000
    worker_cpu_seconds: int = 2
    worker_memory_bytes: int = 256*1024*1024
    long_cells: bool = False
    locate: bool = False

    def validate(self):
        if (type(self.enabled) is not bool or type(self.max_cell_rows) is not int
                or type(self.long_cells) is not bool or type(self.locate) is not bool):
            raise ValueError('explicit typed cell configuration required')
        # Future larger budgets need independent review/config/native evidence.
        # Ownership and per-primitive receipts do not assume cell == one chunk.
        if not self.long_cells and self.max_cell_rows != CAP4_ROWS:
            raise ValueError('only cap4 integration proof is currently enabled')
        if self.long_cells and not CAP4_ROWS < self.max_cell_rows <= LONG_ROWS_CEILING:
            raise ValueError('explicit long cells need 5..32 total rows')

    @property
    def long(self):
        return self.long_cells


class CellAuthorityExpired(ValueError):
    pass


def cell_action_schema(max_rows=CAP4_ROWS):
    """Explicit experimental grammar; never appended to an ordinary tool."""
    return {'type':'object','additionalProperties':False,'properties':{
        'kind':{'type':'string','enum':['python_cell']},
        'cell_id':{'type':'string','minLength':1,'maxLength':128},
        'code':{'type':'string','minLength':1,'maxLength':16384},
        'row_budget':{'type':'integer','minimum':0,'maximum':max_rows}},
        'required':['kind','cell_id','code','row_budget']}


class PlannerCellOwner:
    def __init__(self, brain, directory, *, config=CellConfig()):
        config.validate()
        if not config.enabled:
            raise ValueError('planner Python cells disabled')
        self.brain, self.runtime, self.config = brain, brain.runtime, config
        self.directory = directory
        if config.locate:
            from ..perception.public_locate import PublicRGBLocator
            self.locator = PublicRGBLocator(brain.runtime)
            self.cells = PlannerCells(directory/'worker', enabled=True, line_budget=config.max_line_events,
                cpu_seconds=config.worker_cpu_seconds,memory_bytes=config.worker_memory_bytes,
                methods=LOCATE_METHODS)
        else:
            self.cells = PlannerCells(directory/'worker', enabled=True, line_budget=config.max_line_events,
                cpu_seconds=config.worker_cpu_seconds,memory_bytes=config.worker_memory_bytes)
        self.authorization, self.awaiting, self.namespace_identity = None, None, None
        self.used_rows, self.closed = 0, False
        self.acknowledged = []

    def journal(self, kind, payload, packet=None, call_id=None):
        c = self.brain.context_controller
        if not getattr(c, 'staged', False):
            raise ValueError('Python cells require actual staged Context')
        # Results belong to the delivered origin even when returned in a later
        # fresh packet. Reset retention must not lose settled cell feedback just
        # because it was produced without an additional provider call.
        if call_id is None:
            call_id = (self.authorization or {}).get('origin_call_id')
        return c.stage_log('python_cell_'+kind, payload, packet, call_id)

    def _binding_source(self, packet, binding):
        from ..planner_code import _source
        from ..contracts import digest
        source = _source(self.runtime, packet, binding)
        configuration = self.runtime.identity.get('configuration_sha256')
        if configuration != digest(self.runtime.cfg):
            raise CellAuthorityExpired('full frozen runtime configuration changed')
        source['configuration_sha256'] = configuration
        return source, digest({'episode_id':source['episode_id'], 'context_epoch':source['context_epoch'],
            'task_binding':source['task_binding'], 'limits_sha256':source['limits_sha256'],
            'configuration_sha256':configuration})

    def begin(self, *, cell_id, code, row_budget, origin_call_id, packet, binding):
        from ..planner_code import cap
        c, r = self.brain.context_controller, self.runtime
        if (self.closed or self.authorization is not None or self.cells.active is not None
                or c.stage_response_call != origin_call_id or c.broken or c.awaiting_delivery
                or c.stage_submission is not None or r.cfg.get('mode') != 'planner'
                or r.cfg['review'].get('planner_code') is not True
                or not r.cfg['review'].get('idle_wait')):
            raise ValueError('only the sole actually delivered planner call may authorize a new cell')
        visible = c.stage_records.read(kind='visible_envelope', call_id=origin_call_id)
        expected = dict(kind='python_cell',cell_id=cell_id,code=code,row_budget=row_budget)
        if not visible or visible[-1]['payload']['envelope'].get('action') != expected:
            raise ValueError('cell source/budget must equal the actually delivered Context envelope')
        source, identity = self._binding_source(packet, binding)
        if self.namespace_identity is not None and identity != self.namespace_identity:
            self.close('namespace_epoch_leaf_or_limits_changed')
            raise CellAuthorityExpired('persistent namespace belongs to a retired source scope')
        # cap4: the whole cell fits one correction cap. Long: the total is only
        # reserved against remaining original Native rows (no renewal); each
        # primitive is checked against the correction cap in _envelope.
        limit = (min(self.config.max_cell_rows, r.cfg['native_step_limit']-r.gate.step) if self.config.long
                 else min(self.config.max_cell_rows, cap(r.method.limits), r.cfg['native_step_limit']-r.gate.step))
        if type(row_budget) is not int or not 0 <= row_budget <= limit:
            raise ValueError('cell row budget exceeds declared/current Native or correction budget')
        if cell_id in self.cells.records:
            raise ValueError('settled/unknown cell cannot be silently reauthorized; inspect its result')
        authorization = dict(protocol=PROTOCOL, cell_id=cell_id, source=source, identity=identity,
            origin_call_id=origin_call_id, row_budget=row_budget, initial_eef=copy.deepcopy(packet['current_eef']),
            code_sha256=__import__('hashlib').sha256(code.encode()).hexdigest(),
            scope='computation authority only; each motion still needs fresh Kernel admission/receipt')
        if self.config.long:
            authorization.update(feature=LONG_FEATURE, max_cell_rows=self.config.max_cell_rows,
                primitive_row_cap=cap(r.method.limits))
            self.metrics = dict(started=time.monotonic(), turns=0,
                pending_estimate_start=self._pending_estimate())
        self.journal('authorized', authorization, packet, origin_call_id)
        self.cells.submit(cell_id, code)
        self.authorization = authorization
        self.namespace_identity = identity
        self.used_rows, self.acknowledged = 0, []
        # Source code is a host audit artifact, not repeated model/reset context.
        path = self.directory/(cell_id.encode().hex()+'.py')
        path.write_text(code)

    def _current(self, packet):
        if self.closed or self.authorization is None:
            raise CellAuthorityExpired('no active cell authority')
        a = self.authorization
        try:
            _, identity = self._binding_source(packet, a['source']['task_binding'])
        except (ValueError, RuntimeError):
            self.close('source_unavailable_or_binding_changed')
            raise
        if identity != a['identity']:
            self.close('epoch_leaf_or_limits_changed')
            raise CellAuthorityExpired('cell epoch/leaf/limits changed; namespace and authority retired')
        r = self.runtime
        r.check_llm_budget()
        if r.gate.deadline is not None and time.monotonic() >= r.gate.deadline:
            self.close('existing_deadline')
            raise CellAuthorityExpired('existing execution deadline elapsed')
        return a

    def public_state(self, packet):
        from ..contracts import plain
        a = self._current(packet)
        return dict(protocol=PROTOCOL, native_step=self.runtime.gate.step, sim_time_s=packet['sim_time_s'],
            context_epoch=a['source']['context_epoch'], task_binding=copy.deepcopy(a['source']['task_binding']),
            current_eef=copy.deepcopy(packet['current_eef']),
            gripper_commands=plain(self.runtime.method.gripper_commands),
            remaining_cell_rows=a['row_budget']-self.used_rows,
            scope='public link6 EEF and previous grip commands; not TCP/contact/task success')

    def _settle_previous(self, packet):
        if self.awaiting is None:
            return
        p, r = self.awaiting, self.runtime
        a = self._current(packet)
        if (r.gate.pending is not None or r.gate.inflight is not None or r.executing is not None
                or r.gate.step != p['end_step'] or r.observed_step != r.gate.step):
            raise RuntimeError('previous cell primitive has no committed matching post-observation')
        traces = {}
        for kind in ('native_action_authorized','oeh_receipt','action_executed'):
            rows = [e['payload'] for e in r.events if e['kind']==kind]
            traces[kind] = {x['trace_id']:x for x in rows}
        selected = [x for x in r.events if x['kind']=='native_action_authorized'
                    and p['start_step'] <= x['payload']['step'] < p['end_step']]
        if len(selected) != p['executed_rows']:
            raise RuntimeError('cell receipt count is not physically acknowledged')
        for entry in selected:
            ticket = entry['payload']; trace = ticket['trace_id']
            if (trace not in traces['oeh_receipt'] or trace not in traces['action_executed']
                    or traces['oeh_receipt'][trace]['executed_action_sha256'] != ticket['action_sha256']
                    or traces['action_executed'][trace]['sha256'] != ticket['action_sha256']):
                raise RuntimeError('cell Native receipt/authorization hash mismatch')
        value = dict(status='known_receipt', executed_rows=p['executed_rows'], native_step=r.gate.step,
            public_state=self.public_state(packet), physical_effect_verified=False,
            task_success_verified=False, cell_id=a['cell_id'], primitive_id=p['call_id'])
        self.journal('primitive_feedback', value, packet, p['call_id'])
        self.cells.reply(p['rpc'], value)
        self.awaiting = None

    def _envelope(self, rpc, packet):
        from ..planner_code import IR_SCHEMA
        from ..review import angle_between
        a = self.authorization
        params = rpc['params']
        if rpc['method'] == 'eef_target':
            if set(params) != {'arm','position','quaternion_wxyz','steps','gripper','assessment'}:
                raise ValueError('exact typed EEF parameters required')
            if params['arm'] not in ('left','right'):
                raise ValueError('explicit arm required')
            initial = a['initial_eef'][params['arm']]
            if (np.linalg.norm(np.asarray(params['position'])-initial['position']) > self.runtime.method.limits['correction_max_translation_m']+1e-9
                    or angle_between(initial['quaternion_wxyz'], params['quaternion_wxyz']) > self.runtime.method.limits['correction_max_rotation_rad']+1e-9):
                raise ValueError('cell target exceeds INITIAL cell envelope; no per-primitive renewal')
            program = dict(schema=IR_SCHEMA, allowed_arms=[params['arm']], commands=[dict(kind='eef_target',
                arm=params['arm'], steps=params['steps'], target={k:params[k] for k in ('position','quaternion_wxyz','gripper')})],
                evidence_refs=[], assumptions=['Explicit primary Python program; no inferred physical success.'])
            action = dict(request_id=packet['request_id'], mode='code', steps=params['steps'],
                reason='Execute one explicitly requested Python-cell EEF primitive.', candidate_id=None,
                assessment=params['assessment'], program=program)
        elif rpc['method'] == 'hold':
            if set(params) != {'steps','assessment'} or params['steps'] != 1:
                raise ValueError('exact one-row explicit hold required')
            action = dict(request_id=packet['request_id'],mode='hold',steps=1,
                reason='Execute one explicitly requested Python-cell hold primitive.',candidate_id=None,
                assessment=params['assessment'],edit=None,target=None)
        else:
            raise ValueError('no other typed motion primitive is available')
        if type(action['steps']) is not int or action['steps'] <= 0 or self.used_rows+action['steps'] > a['row_budget']:
            raise ValueError('declared cell Native row budget exhausted')
        if self.config.long:
            from ..planner_code import cap
            if action['steps'] > cap(self.runtime.method.limits):
                raise ValueError('one cell primitive exceeds the per-command correction cap')
        return dict(action=action, memory_update=None, memory_query=[], stmem_working_set=None,
                    semmem_update=None, task_binding=copy.deepcopy(a['source']['task_binding']), after_action=[])

    async def run_turn(self, ctx, packet):
        try:
            return await self._run_turn(ctx,packet)
        except WorkerExited as exc:
            # A resource/worker-only failure is recoverable computation feedback
            # ONLY when all physical work has an exact known receipt boundary.
            r,a=self.runtime,self.authorization
            known=bool(a is not None and r.gate.pending is None and r.gate.inflight is None
                and r.executing is None and r.observed_step==r.gate.step
                and r.gate.step==a['source']['native_step']+self.used_rows)
            authorized=[e['payload'] for e in r.events if e['kind']=='native_action_authorized'
                        and a and e['payload']['step']>=a['source']['native_step']]
            receipts={e['payload']['trace_id']:e['payload'] for e in r.events if e['kind']=='oeh_receipt'}
            executed={e['payload']['trace_id']:e['payload'] for e in r.events if e['kind']=='action_executed'}
            known=known and len(authorized)==self.used_rows and all(
                t['trace_id'] in receipts and t['trace_id'] in executed
                and receipts[t['trace_id']]['executed_action_sha256']==t['action_sha256']
                and executed[t['trace_id']]['sha256']==t['action_sha256'] for t in authorized)
            if not known:
                self.close('worker_exit_with_unknown_native_boundary')
                raise RuntimeError('worker exit cannot resume: Native delivery unknown') from exc
            summary=dict(cell_id=a['cell_id'],status='error',error_type='WorkerResourceOrChannelExit',
                acknowledged_rows=self.used_rows,physical_effect_verified=False,
                native_boundary='all acknowledged; no pending physical work',worker_exitcode=self.cells.process.exitcode)
            self.cells.records[a['cell_id']].update(status='error',result=summary)
            self.cells.active=None
            self.journal('result',summary,packet)
            from ..planner_python_cells import queue_result
            queue_result(self.brain,summary,packet)
            self.close('known_boundary_worker_exit')
            return 'completed'

    async def _run_turn(self, ctx, packet):
        """At most one primitive in this fresh actual Runtime/Kernel turn.

        The first turn was authorized by an actual primary delivery. Later turns
        derive authority from that frozen cell, not fabricated model deliveries.
        Every primitive has a distinct actual Context/TaskTree/Kernel identity.
        """
        from ..context.operation_records import record
        from ..planner import check_decision
        from ..planner_code import decision as code_decision
        from ..review import validate_teacher_response
        from ..memory.task_tree_runtime import validate_binding, source
        brain, r = self.brain, self.runtime
        self._current(packet)
        self._settle_previous(packet)
        if self.config.long:
            self.metrics['turns'] += 1
        while True:
            self._current(packet)
            rpc = self.cells.poll()
            if rpc is None:
                await asyncio.sleep(.01)  # Real WAIT/window remains owned by Runtime.
                continue
            if rpc['kind'] == 'result':
                summary = dict(cell_id=rpc['cell_id'], status=rpc['status'], error_type=rpc['error_type'],
                    value=rpc['value'], output=rpc['output'], acknowledged_rows=self.used_rows,
                    physical_effect_verified=False, scope='cell finished; not subgoal/native success')
                from ..planner_python_cells import queue_result, result_projection
                raw_path = self.directory/(rpc['cell_id'].encode().hex()+'.result.json')
                raw_path.write_text(json.dumps(summary,sort_keys=True,allow_nan=False))
                self.journal('result', result_projection(summary), packet)
                if self.config.long:
                    self._journal_metrics(packet)
                queue_result(brain,summary,packet)
                self.authorization = None
                return 'completed'
            if rpc['method'] == 'public_state':
                if rpc['params'] != {}: raise ValueError('public_state takes no arguments')
                self.cells.reply(rpc, self.public_state(packet))
                continue
            if rpc['method'] == 'locate':
                await self._locate(rpc, packet)
                continue
            call_id = self.authorization['cell_id']+':primitive:'+str(rpc['sequence'])
            try:
                envelope = self._envelope(rpc, packet)
            except (ValueError, TypeError, KeyError) as exc:
                # Pure pre-admission rejection is known zero execution. Return
                # an ordinary cell exception, never invent a Native receipt.
                self.journal('primitive_rejected',dict(primitive_id=call_id,
                    error_type=type(exc).__name__,executed_rows=0),packet,call_id)
                self.cells.reply(rpc,{'error_type':type(exc).__name__,'executed_rows':0},ok=False)
                continue
            self.journal('derived_dispatch_authorized', dict(origin_call_id=self.authorization['origin_call_id'],
                cell_id=self.authorization['cell_id'], cell_source_sha256=self.authorization['code_sha256'],
                primitive_id=call_id, observation_id=packet['observation_id'],native_step=r.gate.step,
                scope='typed cell authority; NOT an additional LLM response'), packet, call_id)
            # Explicit Context derived-authority entry: never assign the
            # provider delivery marker to a fabricated model call. Normal
            # domain dispatch, guards and Kernel admission still run.
            dispatched = await brain.context_controller.dispatch_cell_primitive(
                brain,envelope,packet,call_id,self)
            action, binding = dispatched['action'], dispatched['task_binding']
            check_decision(r, action, binding)
            decision = (code_decision(r,action,packet,binding) if action['mode']=='code' else
                validate_teacher_response(action,packet,r.method.limits,planner=True))
            validate_binding(r,binding,decision)
            refusal = r.review_guard_refusal(packet,decision,action['assessment'])
            if refusal is not None: raise ValueError('cell primitive refused: '+refusal)
            tree = r.task_tree
            if decision['mode'] != 'hold':
                tree.record_attempt(call_id,binding,source=source(packet,call_id),action=decision)
            start = r.gate.step
            r.task_action_binding = copy.deepcopy(binding)
            brain.task_proposal_result = None
            try:
                refusal = await brain._propose(ctx,packet,decision,action['assessment'])
            except BaseException:
                record(brain,packet,call_id,'action','cancelled_result_unknown')
                self.close('primitive_result_unknown')
                raise
            finally:
                r.task_action_binding = None
            outcome = brain.task_proposal_result
            if refusal is not None or not isinstance(outcome,dict) or outcome.get('outcome') != 'executed':
                self.close('primitive_not_executed_or_unknown')
                raise RuntimeError('cell primitive not confirmed; never replayed')
            count = r.gate.step-start
            if not 0 < count <= action['steps']:
                self.close('receipt_count_unknown')
                raise RuntimeError('cell receipt prefix is unknown')
            record(brain,packet,call_id,'action','result_recorded',result=outcome)
            if decision['mode'] != 'hold': tree.record_result(call_id,outcome)
            self.used_rows += count
            self.acknowledged.append(dict(primitive_id=call_id,start_step=start,end_step=r.gate.step,rows=count))
            self.journal('primitive_known_prefix', dict(primitive_id=call_id,requested_rows=action['steps'],
                acknowledged_rows=count,start_step=start,end_step=r.gate.step,physical_effect_verified=False),packet,call_id)
            if count != action['steps'] or r.gate.stopped:
                self.close('terminal_known_prefix')
                return 'terminal_prefix'
            self.awaiting = dict(rpc=rpc,start_step=start,end_step=r.gate.step,
                                 executed_rows=count,call_id=call_id)
            return 'motion'  # Fresh host packet/committed postobs resumes worker.

    async def _locate(self, rpc, packet):
        # Read-only measurement: zero Native rows, no Memory/TaskTree write. A
        # failure is returned to the cell as an ordinary exception.
        params = copy.deepcopy(rpc['params'])
        record = dict(sequence=rpc['sequence'], params=params, observation_id=packet['observation_id'],
                      native_step=self.runtime.gate.step, executed_rows=0)
        try:
            value = await asyncio.to_thread(self.locator, params)
        except Exception as exc:
            self.journal('locate', dict(record, error_type=type(exc).__name__), packet)
            self.cells.reply(rpc, {'error_type': type(exc).__name__, 'executed_rows': 0}, ok=False)
            return
        self._current(packet)  # authority may not lapse while the measurement ran
        self.journal('locate', dict(record, result=value), packet)
        self.cells.reply(rpc, value)

    def _pending_estimate(self):
        # Local estimate of context input accumulated for the next primary call
        # (text + vision); billed input/cache/output stay on that call's usage.
        attribution = getattr(self.brain.context_controller, 'attribution', None)
        if attribution is None or attribution.unknown:
            return None
        return sum(attribution.pending.values())

    def _journal_metrics(self, packet):
        m, start, now = self.metrics, self.metrics['pending_estimate_start'], self._pending_estimate()
        self.journal('metrics', dict(cell_id=self.authorization['cell_id'], feature=LONG_FEATURE,
            packets_during_cell=m['turns'], acknowledged_rows=self.used_rows,
            primitives=len(self.acknowledged), wall_seconds=round(time.monotonic()-m['started'], 3),
            accumulated_input_estimate=(None if start is None or now is None else now-start),
            scope='host measurement of intermediate context accumulation; not billed usage'), packet)

    def close(self, reason='owner_closed'):
        if self.closed: return
        self.closed = True
        self.cells.close(reason)
        self.journal('retired', dict(reason=reason, acknowledged=copy.deepcopy(self.acknowledged),
            current_cell_id=(self.authorization or {}).get('cell_id'), opaque_namespace_restorable=False,
            scope='dated audit only; no Python/Code action authority restored'))
        self.authorization = None
