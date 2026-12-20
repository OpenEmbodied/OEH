"""Staged policy implementation mixed into the existing Context controller."""
import copy
import hashlib
import json

from .context_controller import BaseContextController
from .interaction_records import InteractionRecords, encoded
from .reset_capacity import estimate, exceeds_capacity
from . import reset_seed


class StageReset:
    def init_stage(self):
        self.stage_notice = None
        self.stage_submission = None
        self.stage_response_call = None
        self.stage_recent_call = None
        self.stage_errors = {}
        self.stage_seen_controls = set()
        self.stage_reset_requests = set()
        self.stage_has_noncontrol = False
        self.stage_seed = None
        self.stage_receipt = None
        self.stage_phase = 'initial'
        self.stage_packet = None
        self.stage_operation = 0
        self.stage_last_failed_operation = None
        self.stage_last_failed_scope = None
        self.stage_operation_scopes = {}
        self.stage_pending_operations = {}
        self.stage_initial = True
        self.stage_context_retention = None
        self.stage_epoch_start_time_s = None
        self.stage_last_capacity = None
        try:
            self.stage_records = InteractionRecords(self.runtime.output / 'context' / 'interactions', self.runtime.episode_id, artifact_root=self.runtime.output)
            if self.stage_records.rows:
                raise ValueError('existing staged episode journal requires explicit recovery; cannot replay operations')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.stage_fail('context_record_unavailable', exc)

    def stage_fail(self, code, error=None):
        from ..teacher import TeacherFatal
        self.broken = self.requires_recovery = self.discard_response = True
        self.runtime.context_recovery_pending = True
        raise TeacherFatal(str(error or code), [{'code': code, 'fatal': True}]) from error

    def stage_log(self, kind, payload, packet=None, call_id=None, operation_id=None, source_refs=()):
        packet = packet or self.stage_packet or {}
        try:
            return self.stage_records.append(kind, self.image_refs.symbolize(payload), epoch=self.generation,
                request_id=packet.get('request_id'), sim_time_s=packet.get('sim_time_s'),
                call_id=call_id, operation_id=operation_id, source_refs=source_refs)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.stage_fail('context_record_failed', exc)

    def stage_source(self, relative_path):
        try:
            payload = (self.runtime.output / relative_path).read_bytes()
            return {'path': relative_path, 'sha256': hashlib.sha256(payload).hexdigest()}
        except OSError as exc:
            self.stage_fail('context_source_unavailable', exc)

    def stage_recent(self):
        if self.stage_recent_call is None:
            return None
        try:
            records = self.stage_records.read(call_id=self.stage_recent_call)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.stage_fail('context_record_unavailable', exc)
        return {'call_id': self.stage_recent_call, 'scope': 'historical_claims_and_results_not_new_actions',
                'records': records}

    def stage_operation_record(self, packet, call_id, operation, status, details):
        if status == 'started':
            self.stage_operation += 1
            operation_id = f'{call_id}:{operation}:{self.stage_operation}'
            self.stage_pending_operations[(call_id, operation)] = operation_id
            inputs = details.get('inputs')
            scope = {'update_id': inputs['update_id']} if operation == 'semmem_update' and isinstance(inputs, dict) and 'update_id' in inputs else inputs
            self.stage_operation_scopes[(call_id, operation)] = hashlib.sha256(encoded(scope)).hexdigest() if scope is not None else None
            kind = 'operation_requested'
        else:
            operation_id = self.stage_pending_operations.get((call_id, operation))
            kind = 'operation_returned'
        scope = self.stage_operation_scopes.get((call_id, operation))
        row = self.stage_log(kind, {'operation': operation, 'status': status, **details}, packet,
                             call_id, operation_id)
        result = details.get('result')
        failed = isinstance(result, dict) and result.get('status') in ('update_failed', 'query_failed', 'error', 'failed')
        if status == 'exception' or failed:
            self.stage_errors[row['sequence']] = {'request_id': packet['request_id'],
                'operation': operation, 'operation_scope': scope, 'recoverable': True,
                'feedback': {'status': status, **copy.deepcopy(details)}}
        if status == 'result_unknown' or operation == 'action' and status == 'exception':
            self.stage_fail('context_operation_unknown')
        if status in ('exception', 'cancelled_result_unknown'):
            if details.get('commit_status') == 'unknown' or details.get('error_type') in ('OSError', 'TimeoutError') or status == 'cancelled_result_unknown':
                self.stage_fail('context_operation_unknown')
        if status == 'exception':
            self.stage_last_failed_operation = operation
            self.stage_last_failed_scope = scope
        if status != 'started':
            self.stage_pending_operations.pop((call_id, operation), None)
            self.stage_operation_scopes.pop((call_id, operation), None)
        if status == 'returned':
            result = details.get('result')
            failed = isinstance(result, dict) and (result.get('status') in ('update_failed', 'query_failed', 'error', 'failed'))
            if not failed:
                for key, value in list(self.stage_errors.items()):
                    if value['request_id'] == packet['request_id'] and value.get('operation') == operation and value.get('operation_scope') == scope and value.get('recoverable'):
                        self.stage_log('feedback_resolved', {'feedback_sequence': key, 'by_operation': operation_id}, packet, call_id)
                        self.stage_errors.pop(key)

    async def stage_observation(self, brain, packet, images, intro):
        if self.broken:
            self.stage_fail('context_reset_blocked')
        if self.stage_packet is None:
            self.stage_epoch_start_time_s = reset_seed._sim_time(packet.get('sim_time_s'))
        self.stage_packet = copy.deepcopy(packet)
        for sequence, issue in list(self.stage_errors.items()):
            feedback = issue['feedback']
            if issue['request_id'] != packet['request_id'] and feedback.get('no_execution') is True:
                self.stage_log('feedback_resolved', {'feedback_sequence': sequence,
                    'replacement_decision_request': packet['request_id']}, packet)
                self.stage_errors.pop(sequence)
        if self.stage_seed is not None:
            self.stage_fail('context_reset_unconfirmed')
        self.stage_log('received_input', {'packet': packet, 'image_source': 'Memory manifest'}, packet)
        # Initial input also uses one full recovery, not a duplicated camera set.
        self.requires_recovery = self.requires_recovery or self.stage_initial
        await BaseContextController.add_observation(self, brain, packet, images, intro,
                                                    include_images=not self.requires_recovery)

    async def stage_prepare(self, brain, packet, *, pruned=None):
        if self.broken:
            self.stage_fail('context_reset_blocked')
        if self.stage_packet is None:
            self.stage_epoch_start_time_s = reset_seed._sim_time(packet.get('sim_time_s'))
        self.stage_packet = copy.deepcopy(packet)
        if self.stage_seed is not None:
            if packet['request_id'] != self.prepared_request:
                self.stage_fail('context_reset_stale')
            latest = await self.fetcher.fetch(packet['request_id'])
            if latest != self.fetched_turn or await reset_seed.action_evidence(self.runtime, start_time_s=self.stage_seed['history']['window']['requested_start_time_s']) != self.stage_seed['history']:
                self.stage_fail('context_reset_stale')
            return None
        for reply, images in self.replies:
            self.stage_log('reply_prepared', {'reply': reply, 'images': images}, packet)
        if self.stage_initial:
            self.requires_recovery = True
        notification = await BaseContextController.prepare_turn(self, brain, packet, pruned=pruned)
        if self.prepared_delivery['full']:
            images, _, missing = self._scene_images(self.fetched_turn)
            if missing or len(images) != brain.views:
                self.stage_fail('context_required_images_missing')
            self.append_packet(brain, json.dumps({'stmem_current': self.fetched_turn['spatial'],
                                                'working_set': brain.working_set}), [])
        capacity = estimate(self, brain, brain.conversation.items, seed=self.stage_initial)
        if capacity['estimated_input'] >= self.settings['soft_limit'] and self.stage_notice is None:
            notice = {'epoch': self.generation, 'request_id': packet['request_id'],
                      'estimated_input': capacity['estimated_input'], 'soft_limit': self.settings['soft_limit'],
                      'hard_limit': self.settings['hard_limit'],
                      'hard_limit_enforced': self.settings.get('enforce_budget', True), 'source': capacity['source'],
                      'instruction': ('At a suitable stage request context_control reset; in planner mode prefer '
                          'after_action reset on a normal motion. A standalone reset still excludes adjuncts.')}
            if not self.settings.get('enforce_budget', True):
                notice['instruction'] += (' The numeric hard_limit is a reference only: local hard capacity refusal '
                                          'is disabled. The soft notice and real reset protocol remain enabled; '
                                          'provider capacity and errors still apply.')
            row = self.stage_log('notice_prepared', notice, packet)
            self.stage_notice = {'sequence': row['sequence'], 'delivered': False}
            self.append_packet(brain, json.dumps({'context_reset_notice': notice}), [])
        retention_window = await reset_seed.execution_window(self.runtime)
        retention_window['instruction'] = ('Provide execution_history_start_time_s on reset: null uses current node start; '
            'choose an earlier simulation time if needed, never later. Past execution retains receipts only, '
            'including unknown-time and boundary-overlap exceptions.')
        self.append_packet(brain, json.dumps({'execution_history_retention': retention_window}), [])
        self.append_packet(brain, json.dumps({'context_control_state': {'epoch': self.generation,
            'notice_delivered': bool(self.stage_notice and self.stage_notice['delivered']),
            'context_retention': self.stage_context_retention or {
                'time_domain': 'episode_simulation_seconds',
                'epoch_start_snapshot_time_s': self.stage_epoch_start_time_s,
                'execution_evidence': retention_window,
                'scope': 'initial epoch; ordinary context has not been reset'}}}), [])
        capacity = estimate(self, brain, brain.conversation.items, seed=self.stage_initial)
        self.stage_last_capacity = capacity
        self.stage_log('capacity', capacity, packet)
        if exceeds_capacity(self, capacity):
            self.stage_fail('context_input_capacity_exceeded')
        return notification

    def on_submission(self, brain, packet, body, request_id):
        if not self.staged:
            return
        if self.stage_submission is not None or self.broken:
            self.stage_fail('context_submission_unknown')
        if self.runtime.closed or self.runtime.review.closed(packet['request_id']):
            self.stage_fail('context_request_expired')
        if self.stage_seed is not None:
            # Ensure no mutation occurred between staging and the actual wire body.
            digest = hashlib.sha256(encoded(self.materialize(self.stage_seed['body']))).hexdigest()
            if digest != hashlib.sha256(encoded(body)).hexdigest():
                self.stage_fail('context_seed_changed')
        input_ref = self.stage_source(f'teacher/call-{brain.calls:04d}.json')
        row = self.stage_log('seed_submitted' if self.stage_seed else 'model_submitted',
            {'submission_id': request_id, 'input_artifact': input_ref,
             'wire_sha256': hashlib.sha256(encoded(body)).hexdigest(),
             'seed_hash': self.stage_seed['hash'] if self.stage_seed else None}, packet, source_refs=[input_ref])
        self.stage_submission = {'sequence': row['sequence'], 'request_id': packet['request_id'],
                                 'output_path': f'teacher/call-{brain.calls:04d}-output.json',
                                 'submission_id': request_id, 'seed_hash': self.stage_seed['hash'] if self.stage_seed else None}
        self.stage_phase = 'submitted'
        if getattr(self, '_provider_reconstruction', None) is not None:
            from .provider_reconstruction import on_submission
            on_submission(self, request_id, body)

    def stage_failure(self, error):
        self.broken = self.requires_recovery = self.discard_response = True
        self.runtime.context_recovery_pending = True
        safe_fields = ('code', 'type', 'status', 'attempt', 'account', 'retry', 'fatal',
                       'delivery_state', 'automatic_replay_safe', 'account_registry_status')
        provider_errors = [{key: item[key] for key in safe_fields if key in item}
                           for item in getattr(error, 'errors', []) if isinstance(item, dict)]
        # This is diagnostic identity only. It does not reopen the broken
        # controller, authorize retries or prove that physical execution is safe.
        from ..codex_teacher import public_turn_delivery
        for source, recorded in zip((item for item in getattr(error, 'errors', [])
                                    if isinstance(item, dict)), provider_errors):
            delivery = public_turn_delivery(source.get('turn_delivery'))
            if delivery is not None:
                recorded['turn_delivery'] = delivery
        self.stage_log('delivery_unknown', {'error_type': type(error).__name__, 'submission': self.stage_submission,
                                           'provider_errors': provider_errors,
                                           'diagnostics_do_not_authorize_replay': True})
        self.stage_phase = 'unknown'

    def stage_delivery(self, data):
        submission = self.stage_submission
        output = data.get('output') or []
        calls = [item for item in output if item.get('type') == 'function_call']
        call_id = calls[0].get('call_id') if len(calls) == 1 else None
        output_ref = self.stage_source(submission['output_path']) if submission else None
        self.stage_log('model_output', {'output': output, 'usage': data.get('usage'), 'response_id': data.get('id'),
                                       'submission': submission, 'capacity_estimate': self.stage_last_capacity,
                                       'input_estimate_error': ((data.get('usage') or {}).get('input_tokens', 0) - self.stage_last_capacity['estimated_input'])
                                           if self.stage_last_capacity and (data.get('usage') or {}).get('input_tokens') is not None else None}, call_id=call_id, source_refs=[output_ref] if output_ref else [])
        codex = data.get('codex') or {}
        thread = codex.get('thread_id')
        lost = any(item.get('event') == 'thread/compacted' or item.get('item') == 'contextCompaction'
                   for item in codex.get('native_items', []) if isinstance(item, dict))
        invalid = (not submission or not thread or lost or self.runtime.closed or
                   self.runtime.review.closed(submission['request_id']))
        if self.stage_seed:
            invalid = invalid or thread == self.old_thread
        elif self.thread_id and thread != self.thread_id:
            invalid = True
        if invalid:
            self.stage_log('delivery_rejected', {'thread_id': thread, 'submission': submission})
            self.stage_fail('context_delivery_unknown')
        if getattr(self, '_provider_reconstruction', None) is not None:
            from .provider_reconstruction import on_delivery, Refused
            try:
                on_delivery(self, data)
            except Refused as exc:
                self.stage_fail('provider_reconstruction_delivery_unknown', exc)
        # Persist confirmation before opening the action gate. Teacher has already
        # settled provider usage by the time this callback runs.
        self.stage_log('reset_confirmed' if self.stage_seed else 'delivery_confirmed',
                       {'submission': submission, 'thread_id': thread})
        self.thread_id = thread
        BaseContextController.on_delivery(self, data)
        if self.stage_seed:
            self.stage_log('control_receipt_delivered', self.stage_receipt)
            self.stage_seed = None
            self.stage_receipt = None
            self.awaiting_delivery = False
            self.prepared_request = None
            self.stage_notice = None
        elif self.stage_notice:
            self.stage_notice['delivered'] = True
        self.stage_response_call = call_id
        if len(calls) == 1:
            try:
                visible = json.loads(calls[0].get('arguments') or '{}')
            except (ValueError, TypeError):
                visible = None
            action = visible.get('action') if isinstance(visible, dict) else None
            if not (isinstance(action, dict) and action.get('kind') == 'context_control'):
                self.stage_recent_call = call_id
        self.stage_submission = None
        self.stage_initial = False
        self.stage_phase = 'active'

    async def stage_dispatch(self, brain, envelope, packet, call_id, query_state, query_limit, projection):
        from .action_executor import dispatch
        self.stage_last_failed_operation = self.stage_last_failed_scope = None
        if self.broken or call_id != self.stage_response_call:
            raise ValueError('staged action must match the sole delivered model call')
        if not isinstance(envelope, dict):
            raise ValueError('action envelope must be an object')
        action = envelope.get('action')
        if isinstance(action, dict) and action.get('kind') == 'context_control':
            return await self.stage_control(brain, envelope, packet, call_id)
        self.stage_recent_call = call_id
        self.stage_has_noncontrol = True
        self.stage_log('visible_envelope', {'envelope': envelope}, packet, call_id)
        return await dispatch(self, brain, envelope, packet, call_id, query_state, query_limit, projection)

    async def stage_control(self, brain, envelope, packet, call_id, *, carry_replies=False):
        # Controls have a deliberately narrow grammar; validate before any write.
        schema = brain.tool['parameters']
        required = set(schema['required'])
        if set(envelope) not in (required, required - {'after_action'}):
            raise ValueError('invalid context control envelope fields')
        action = envelope['action']
        legacy_fields = {'kind', 'operation', 'request_id', 'expected_epoch', 'reason'}
        if set(action) not in (legacy_fields, legacy_fields | {'execution_history_start_time_s'}):
            raise ValueError('invalid context control action fields')
        if action['operation'] != 'reset' or not isinstance(action['request_id'], str) or not action['request_id']:
            raise ValueError('invalid context control operation/request')
        if not isinstance(action['reason'], str) or not 1 <= len(action['reason']) <= 800:
            raise ValueError('invalid context control reason')
        if any(envelope.get(key) is not None for key in ('stmem_working_set', 'memory_update', 'semmem_update', 'task_binding')) or envelope.get('memory_query') != [] or envelope.get('after_action', []) != []:
            raise ValueError('context reset must be standalone')
        if type(action['expected_epoch']) is not int or action['expected_epoch'] != self.generation or action['request_id'] != packet['request_id']:
            raise ValueError('context reset epoch/request mismatch')
        if not self.stage_notice or not self.stage_notice['delivered'] or not self.stage_has_noncontrol:
            raise ValueError('context reset requires a delivered notice and a non-control interaction')
        if call_id in self.stage_seen_controls or packet['request_id'] in self.stage_reset_requests:
            raise ValueError('duplicate context reset')
        if ((self.replies or brain.conversation.pending) and not carry_replies) or self.stage_submission or self.stage_pending_operations:
            raise ValueError('ordinary replies must be delivered before reset')
        if getattr(self.runtime, 'executing', None) is not None or getattr(getattr(self.runtime, 'gate', None), 'pending', None) is not None:
            raise ValueError('execution is still in flight')
        if self.runtime.closed or self.runtime.review.closed(packet['request_id']):
            raise ValueError('context request expired')
        if not callable(getattr(brain.client, 'reset_context', None)):
            raise ValueError('transport cannot reset')
        from ..planner_python_cells import retire
        retire(brain, 'context_reset', require_known=True)
        retention_window = await reset_seed.execution_window(self.runtime, action.get('execution_history_start_time_s'))
        self.stage_log('reset_requested', {'envelope': envelope, 'execution_history_window': retention_window}, packet, call_id)
        receipt = {'old_epoch': self.generation, 'new_epoch': self.generation + 1,
                   'request_id': packet['request_id'], 'call_id': call_id, 'reason': action['reason'],
                   'execution_history_start_time_s': action.get('execution_history_start_time_s'),
                   'execution_history_window': retention_window}
        try:
            staged, conversation, fetched, history, selection = await reset_seed.build(
                self, brain, packet, receipt, carry_pending=carry_replies)
            capacity = estimate(self, brain, conversation.items, seed=True)
            capacity['epoch'] = self.generation + 1
            if exceeds_capacity(self, capacity):
                raise ValueError('required reset seed exceeds input capacity plus reserve')
            body = conversation.body()
            wire = self.materialize(body)
            max_chars = brain.cfg.get('max_input_chars')
            if max_chars and len(json.dumps(wire, ensure_ascii=True, separators=(',', ':'))) > max_chars:
                raise ValueError('required reset seed exceeds character limit')
            if await self.fetcher.fetch(packet['request_id']) != fetched or await reset_seed.action_evidence(self.runtime, start_time_s=history['window']['requested_start_time_s']) != history:
                raise ValueError('reset sources changed during preparation')
            if self.runtime.closed or self.runtime.review.closed(packet['request_id']):
                raise ValueError('context request expired during preparation')
            if getattr(self.runtime, 'executing', None) is not None or getattr(getattr(self.runtime, 'gate', None), 'pending', None) is not None:
                raise ValueError('execution started during preparation')
            package = copy.deepcopy({'receipt': receipt, 'prompt': brain.prompt, 'tool': brain.tool, 'input': body,
                                     'selection': selection, 'capacity': capacity})
            seed_hash = hashlib.sha256(encoded(package)).hexdigest()
            # The archived package excludes the digest field itself. The actual
            # receipt carries that digest; the submitted wire body has its own hash.
            for item in conversation.items:
                if item.get('type') != 'text':
                    continue
                try:
                    value = json.loads(item['text'])
                except ValueError:
                    continue
                if isinstance(value, dict) and 'context_reset_receipt' in value:
                    value['context_reset_receipt'].update(seed_hash=seed_hash,
                        hash_scope='prepared_package_before_hash_receipt')
                    item['text'] = json.dumps(value)
            conversation.add_error(json.dumps({'context_control_state': {
                'epoch': self.generation + 1, 'notice_delivered': False}}))
            body = conversation.body()
            capacity = estimate(self, brain, conversation.items, seed=True)
            capacity['epoch'] = self.generation + 1
            if exceeds_capacity(self, capacity):
                raise ValueError('reset seed hash receipt exceeds capacity')
            if max_chars and len(json.dumps(self.materialize(body), ensure_ascii=True, separators=(',', ':'))) > max_chars:
                raise ValueError('reset seed hash receipt exceeds character limit')
            self.stage_log('reset_prepared', {**package, 'seed_hash': seed_hash}, packet, call_id)
        except ValueError as exc:
            self.stage_log('reset_rejected', {'reason': str(exc)}, packet, call_id)
            raise
        self.runtime.context_recovery_pending = True
        self.old_thread = self.thread_id
        try:
            for plan in getattr(self.runtime, 'view_plans', {}).values():
                if plan['status'] == 'proposed':
                    plan['status'] = 'context_reset'
                    plan.pop('cap', None)
            brain.client.reset_context()
        except BaseException as exc:
            self.stage_failure(exc)
            raise
        self.generation += 1
        self.stage_context_retention = copy.deepcopy(selection['context_retention'])
        self.stage_receipt = {**receipt, 'seed_hash': seed_hash}
        self.stage_log('reset_committed', self.stage_receipt, packet, call_id)
        brain.conversation = conversation
        self.replies = []  # Any undelivered replies are now in the committed seed.
        brain._input_history_tokens = 0
        self.stage_seed = {'body': body, 'hash': seed_hash, 'history': history}
        self.prepared_request = packet['request_id']
        self.awaiting_delivery = self.requires_recovery = True
        self.delivered_revision = None
        for key in ('spatial_events', 'evidence', 'fetched_turn', 'prepared_delivery', 'recovery_notice'):
            setattr(self, key, getattr(staged, key))
        self.stage_seen_controls.add(call_id)
        self.stage_reset_requests.add(packet['request_id'])
        self.stage_has_noncontrol = False
        self.stage_notice = None
        self.stage_phase = 'reset_committed'
        self.stage_last_capacity = capacity
        self.attribution.retention = 'stage_reset_selected_seed'
        for item in conversation.items:
            if item.get('type') == 'text':
                self.attribution.add('context_reset', item['text'])
            elif item.get('type') == 'image':
                count = self.image_refs.token_estimate([{'image_url': item['url']}])
                if count is None:
                    self.attribution.unknown.add('vision')
                else:
                    self.attribution.pending['vision'] += count
        return {'action': None, 'task_binding': None, 'attempt_id': None,
                'continue_turn': True, 'control_handled': True}

    def stage_feedback(self, brain, value):
        packet = self.stage_packet or {}
        row = self.stage_log('feedback_opened', value, packet, self.stage_response_call)
        # Keep an unresolved issue until an explicit corresponding outcome exists.
        self.stage_errors[row['sequence']] = {'request_id': packet.get('request_id'), 'feedback': copy.deepcopy(value),
            'recoverable': value.get('error_type') == 'recoverable_tool_input', 'operation': value.get('operation', self.stage_last_failed_operation),
            'operation_scope': self.stage_last_failed_scope}
        self.stage_last_failed_operation = None
        self.stage_last_failed_scope = None
        BaseContextController.add_feedback(self, brain, value)
