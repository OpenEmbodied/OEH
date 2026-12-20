"""Opt-in Codex reset: legacy full replay or model-requested selective stage seeds.

The object configuration enables stage-reset-v1; historical string configs retain
full-replay-v1. Hidden provider reasoning cannot be reconstructed by either.
"""
import copy
import hashlib
import json
from types import SimpleNamespace

from .stage_reset import StageReset
from .config import reset_settings
from .context_controller import BaseContextController


class ResetContextController(StageReset, BaseContextController):
    policy = 'reset-policy'

    def __init__(self, runtime):
        super().__init__(runtime)
        self.settings = reset_settings(runtime.cfg['review']['teacher'])
        self.generation = 0
        self.last_reset_call = 0
        self.requested = None
        self.awaiting_delivery = False
        self.old_thread = None
        self.prepared_request = None
        self.broken = False
        self.staged = self.settings.get("strategy") == "stage-reset-v1"
        if self.staged:
            self.init_stage()

    def request_reset(self, reason='explicit_checkpoint'):
        """Runtime request; never a model tool or a Memory mutation."""
        self.requested = str(reason)

    def _defer(self, reason):
        self.runtime.emit('context_reset_deferred', {'reason': reason, 'generation': self.generation})

    async def add_observation(self, brain, packet, images, intro=None):
        if self.staged:
            return await self.stage_observation(brain, packet, images, intro)
        from ..teacher import TeacherFatal, make_conversation
        if self.broken:
            raise TeacherFatal('reset transport state is unknown', [{'code': 'context_reset_blocked'}])
        threshold = self.settings['input_tokens']
        if threshold is not None and brain.conversation.last_input_tokens >= threshold:
            self.requested = self.requested or 'provider_input_threshold'
        if not self.requested or self.awaiting_delivery:
            return await super().add_observation(brain, packet, images, intro)
        reason = None
        if self.generation >= self.settings['max_resets']:
            reason = 'reset_limit'
        elif brain.calls - self.last_reset_call < self.settings['min_calls']:
            reason = 'minimum_call_interval'
        elif self.requires_recovery or self.discard_response:
            reason = 'recovery_pending'
        elif brain.conversation.pending:
            reason = 'undelivered_input'
        elif not self.thread_id:
            reason = 'thread_identity_unknown'
        elif not callable(getattr(brain.client, 'reset_context', None)):
            reason = 'transport_reset_unavailable'
        if reason:
            self._defer(reason)
            return await super().add_observation(brain, packet, images, intro)

        # Stage all input before changing the live thread. Base performs the same
        # read-only request/time validation and current-image materialization.
        staged = BaseContextController(self.runtime)
        staged.fetcher = copy.copy(self.fetcher)
        staged.fetcher.bound_spatial = copy.deepcopy(self.fetcher.bound_spatial)
        staged._image_refs = self.image_refs
        staged.replies = copy.deepcopy(self.replies)
        staged.requires_recovery = True
        staged.recovery_notice = {'reason': 'planned_thread_reset',
                                  'previous_response_not_executed': False}
        conversation = make_conversation(brain.cfg, self.runtime.episode_id,
                                         brain.prompt, brain.tool, brain.views)
        for item in brain.conversation.items:
            if item.get('type') in {'text', 'image'}:
                conversation._add([copy.deepcopy(item)])
            else:
                # Past outputs are attributed records, never live function calls.
                conversation.add_error(json.dumps({'historical_model_output': item}, ensure_ascii=False))
        shadow = SimpleNamespace(conversation=conversation, cfg=brain.cfg, working_set=brain.working_set)
        prior_gate = getattr(self.runtime, 'context_recovery_pending', False)
        try:
            await staged.add_observation(shadow, packet, images, intro, include_images=False)
            await staged.prepare_turn(shadow, packet)
            fetched = staged.fetched_turn
            current = fetched['packet']
            current_images, _, missing_images = staged._scene_images(fetched)
            if missing_images or len(current_images) != brain.views:
                self._defer('current_images_incomplete')
                return await super().add_observation(brain, packet, images, intro)
            if not current.get('previous_result') or staged.memory_status(fetched):
                self._defer('receipt_or_memory_unavailable')
                return await super().add_observation(brain, packet, images, intro)
            if self.runtime.closed or self.runtime.review.closed(packet['request_id']):
                raise TeacherFatal('episode/request closed before reset', [{'code': 'context_reset_closed'}])
            body = staged.materialize(conversation.body())
            if brain.cfg.get('input_context') and brain.cfg['input_context'].get('enforce_budget', True):
                # Preflight existing per-call envelope; actual reservation still
                # belongs to Teacher/its budget wrapper, once, at the real call.
                from .input_context import input_estimate
                estimate = input_estimate(body, brain.prompt, brain.tool, brain.cfg['input_context'])
                if estimate['estimated_input'] > brain.cfg['input_context']['main_call_input_limit']:
                    self._defer('rebuild_input_limit')
                    return await super().add_observation(brain, packet, images, intro)
            if brain.cfg.get('max_input_chars') and len(json.dumps(body, ensure_ascii=True, separators=(',', ':'))) > brain.cfg['max_input_chars']:
                self._defer('rebuild_character_limit')
                return await super().add_observation(brain, packet, images, intro)
            generation = self.generation + 1
            package = {'schema': 'oeh.context-reset.v1', 'generation': generation,
                       'episode_id': self.runtime.episode_id, 'request_id': packet['request_id'],
                       'old_thread': self.thread_id, 'reason': self.requested,
                       'retention': 'all_visible_history', 'modules': fetched['modules'],
                       'prompt': brain.prompt, 'tool': brain.tool, 'input': conversation.body()}
            payload = json.dumps(package, ensure_ascii=False, sort_keys=True).encode()
            directory = self.runtime.output / 'context' / 'resets'
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'generation-{generation:04d}.json'
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(payload)
            temporary.replace(path)
        finally:
            self.runtime.context_recovery_pending = prior_gate

        self.runtime.context_recovery_pending = True
        for plan in getattr(self.runtime, 'view_plans', {}).values():
            if plan['status'] == 'proposed':
                plan['status'] = 'context_reset'
                plan.pop('cap', None)
        self.old_thread = self.thread_id
        try:
            brain.client.reset_context()
        except BaseException:
            self.broken = True
            raise
        brain.conversation = conversation
        brain._input_history_tokens = 0
        self.generation = generation
        self.last_reset_call = brain.calls
        self.awaiting_delivery = True
        self.requested = None
        self.replies = []
        # Replayed content is new provider input in this generation. Preserve
        # episode attribution totals while accounting for the new additions.
        for item in conversation.items:
            if item.get('type') == 'image':
                count = self.image_refs.token_estimate([{'image_url': item['url']}])
                if count is None:
                    self.attribution.unknown.add('vision')
                else:
                    self.attribution.pending['vision'] += count
            else:
                self.attribution.add('context_reset', item.get('text', item))
        self.attribution.retention = 'all_visible_history_replayed'
        self.requires_recovery = True
        self.prepared_request = packet['request_id']
        for key in ('fetcher', 'spatial_events', 'evidence', 'fetched_turn', 'prepared_delivery', 'recovery_notice'):
            setattr(self, key, getattr(staged, key))
        self.delivered_revision = None
        self.runtime.emit('context_reset_started', {'generation': generation, 'old_thread': self.old_thread,
            'request_id': packet['request_id'], 'package': str(path.relative_to(self.runtime.output)),
            'sha256': hashlib.sha256(payload).hexdigest(), 'retention': 'all_visible_history'})

    async def prepare_turn(self, brain, packet, *, pruned=None):
        if self.staged:
            return await self.stage_prepare(brain, packet, pruned=pruned)
        from ..teacher import TeacherFatal
        if self.broken:
            raise TeacherFatal('reset transport state is unknown', [{'code': 'context_reset_blocked'}])
        if self.prepared_request is not None:
            if packet['request_id'] != self.prepared_request:
                raise TeacherFatal('reset request changed before delivery', [{'code': 'context_reset_stale'}])
            latest = await self.fetcher.fetch(packet['request_id'])
            if latest != self.fetched_turn:
                self.broken = True
                raise TeacherFatal('reset snapshot changed before delivery', [{'code': 'context_reset_stale'}])
            return None  # Staged package remains pending through failed calls.
        return await super().prepare_turn(brain, packet, pruned=pruned)

    def on_call_failure(self, error):
        """A submitted request may have been consumed even without a reply."""
        if self.staged:
            return self.stage_failure(error)
        if self.awaiting_delivery:
            self.broken = self.requires_recovery = self.discard_response = True
            self.runtime.context_recovery_pending = True
            self.runtime.emit('context_reset_delivery_unknown', {
                'generation': self.generation, 'error_type': type(error).__name__})

    def on_delivery(self, data):
        if self.staged:
            return self.stage_delivery(data)
        if not self.awaiting_delivery:
            return super().on_delivery(data)
        codex = data.get('codex') or {}
        new_thread = codex.get('thread_id')
        compacted = any(item.get('event') == 'thread/compacted' or item.get('item') == 'contextCompaction'
                        for item in codex.get('native_items', []) if isinstance(item, dict))
        expired = self.runtime.closed or (self.prepared_request is not None and
            self.runtime.review.closed(self.prepared_request))
        if not new_thread or new_thread == self.old_thread or compacted or expired:
            self.requires_recovery = self.discard_response = True
            self.runtime.context_recovery_pending = True
            # The provider may have consumed only part of the replay. Stop rather
            # than accepting an incomplete retry as a complete rebuild.
            self.prepared_request = None
            self.broken = True
            self.runtime.emit('context_reset_delivery_rejected', {'generation': self.generation})
            return
        self.thread_id = new_thread  # Expected transition is not unexpected loss.
        super().on_delivery(data)
        self.awaiting_delivery = False
        self.prepared_request = None
        self.runtime.emit('context_reset_delivered', {'generation': self.generation, 'thread_id': new_thread})

    async def dispatch_actions(self, brain, envelope, packet, call_id, query_state, query_limit, projection=None):
        if self.staged:
            return await self.stage_dispatch(brain, envelope, packet, call_id, query_state, query_limit, projection)
        return await super().dispatch_actions(brain, envelope, packet, call_id, query_state, query_limit, projection)

    def add_feedback(self, brain, value):
        if self.staged:
            return self.stage_feedback(brain, value)
        return super().add_feedback(brain, value)
