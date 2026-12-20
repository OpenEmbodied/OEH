"""Base context organization: read state/memory and deliver it, without proactive resets.

Teacher owns transport, calls and budgets; memory owns facts and plan mutations.
This controller owns delivery bookkeeping and presentation, not task truth.
"""
import copy
import json

from oeh_policy.context import state_context
from oeh_policy.context.stmem_events import SpatialEvents


def initial_prompt(runtime) -> str:
    """The review teacher's developer prompt: the base prompt, then the sections of decision.prompt.

    The base is still this controller's: the configuration mode's prompt (_initial_prompt) and, under RoboDojo outside mode
    review, the terminal contract before it. Both branch on the configuration mode and move with mode ownership (lane G).
    The sections after it are one collect event of decision.prompt (oeh_policy.decision.prompt_service): every active
    section Provider answers, and the definition places the answers by its slot table (order and separators)."""
    prompt = _initial_prompt(runtime)
    if runtime.contract.benchmark == 'robodojo' and runtime.cfg.get('mode') != 'review':
        from ..teacher import prompt_dir
        terminal = (prompt_dir('robodojo') / 'terminal_contract.md').read_text(encoding='utf-8').strip()
        prompt = terminal + '\n\n' + prompt
    from .. import plugins
    from ..decision import prompt_service
    return prompt + prompt_service.render(plugins.HOST, runtime.cfg,
                                          plugins.collect(runtime.cfg, prompt_service.EVENT, runtime))


def _initial_prompt(runtime) -> str:
    """The developer prompt of a runtime's teacher: its benchmark's prompt set, under its schedule."""
    from ..general.profile import enabled as general_enabled
    if general_enabled(runtime.cfg):
        # review.profile general: one prompt for every task, nothing chosen. On the plugin trunk this is the base of
        # initial_prompt; the row decision.prompt.general (active only under the profile) answers no section, so nothing is appended.
        from ..general.prompt import text
        return text()
    from oeh_policy.teacher import execution_contract_prompt, prompt_text
    if runtime.cfg.get('mode') == 'planner':
        from ..llm_contract import interaction_contract, planner_contract
        from ..memory.task_tree import policy_name
        from ..teacher import prompt_dir
        text = planner_contract() + '\n\n' + (prompt_dir(runtime.contract.benchmark) / 'teacher_context.md').read_text(encoding="utf-8")
        text += '\n\n' + interaction_contract(task_tree=policy_name(runtime.cfg.get('semmem')) == 'hierarchical-policy', planner=True)
        from ..active_view import enabled as view_enabled
        if view_enabled(runtime.cfg):
            from ..llm_contract import active_view_contract
            text += '\n\n' + active_view_contract()
        from ..planner_wait import enabled as wait_enabled
        if wait_enabled(runtime.cfg):
            from ..llm_contract import planner_wait_contract
            text += '\n\n' + planner_wait_contract()
        from ..endpoint_feedback import enabled as endpoint_enabled
        if endpoint_enabled(runtime.cfg):
            from ..llm_contract import endpoint_feedback_contract
            text += '\n\n' + endpoint_feedback_contract()
        from ..planner_code import enabled as code_enabled
        if code_enabled(runtime.cfg):
            from ..llm_contract import planner_code_contract
            text += '\n\n' + planner_code_contract()
        from ..planner_python_cells import enabled as cells_enabled
        if cells_enabled(runtime.cfg):
            from ..llm_contract import planner_python_cells_contract
            text += "\n\n" + planner_python_cells_contract(runtime.cfg)
            from ..planner_python_cells import wam_default
            if wam_default(runtime.cfg):
                from ..llm_contract import planner_wam_default_contract
                text += "\n\n" + planner_wam_default_contract()
        # The geometry query (scene.geometry_query): offered when its Provider, through the host, says so; the section's
        # wording is this prompt's (llm_contract).
        from .. import plugins
        from ..perception import geometry_query_definition as geometry
        if geometry.offered(plugins.HOST, runtime.cfg) is not None:
            from ..llm_contract import geometry_query_contract
            text += "\n\n" + geometry_query_contract()
        return execution_contract_prompt(text, runtime)
    if runtime.cfg.get("mode") not in {"review-stmem", "planner"}:
        # The gen72 Review's prompt exactly: no terminal contract, no execution contract.
        return prompt_text(runtime.cfg["review"].get("schedule"), runtime.contract.benchmark, review=True)
    from oeh_policy.memory.memory_prompt import policy_for
    policy = policy_for(runtime.cfg)
    input_context = runtime.cfg["review"].get("teacher", {}).get("input_context")
    if input_context and input_context.get("enforce_budget", True) and not runtime.cfg["review"].get("llm_token_budget"):
        from oeh_policy.context.input_context import bounded_prompt
        return execution_contract_prompt(bounded_prompt(policy), runtime)
    prompt = prompt_text(runtime.cfg["review"].get("schedule"), runtime.contract.benchmark,
                         memory_policy=policy)
    budget=runtime.cfg["review"].get("llm_token_budget") or {}
    if budget.get("scaling"):
        basis=budget["scaling"]
        prompt += (f"\nEpisode token allowance: {budget['limit']} input+output tokens for "
                   f"{basis['native_step_limit']} allowed native steps; reference "
                   f"{basis['base_limit']} tokens / {basis['reference_steps']} steps.\n")
    return execution_contract_prompt(prompt,runtime)


class ContextRecords:
    def action_tool(self):
        from .action_contract import runtime_tool
        return runtime_tool(self.runtime)

    def model_view(self, name):
        """The projection of the context.views view `name` (oeh_policy.context.views_service): what the active view Provider
        answers on the collect event context/views for this runtime. Where its result goes stays this controller's."""
        from .. import plugins
        from . import views_service
        return views_service.view(plugins.HOST, self.runtime, name)

    async def dispatch_actions(self, brain, envelope, packet, call_id, query_state, query_limit, projection=None):
        from .action_executor import dispatch
        return await dispatch(self, brain, envelope, packet, call_id, query_state, query_limit, projection)

    async def dispatch_cell_primitive(self, brain, envelope, packet, call_id, owner):
        from ..planner_python_cells import dispatch_derived
        return await dispatch_derived(self, brain, envelope, packet, call_id, owner)

    @property
    def image_refs(self):
        if not hasattr(self, '_image_refs'):
            from .image_refs import ImageReferences
            self._image_refs = ImageReferences(self.runtime.output / 'context' / 'images')
        return self._image_refs

    @property
    def attribution(self):
        if not hasattr(self, '_attribution'):
            from .token_attribution import TokenAttribution
            self._attribution = TokenAttribution(self.runtime, self.image_refs)
        return self._attribution

    def reference_images(self, images):
        try:
            return self.image_refs.symbolize(images)
        except (OSError, ValueError, KeyError) as exc:
            from oeh_policy.teacher import TeacherFatal
            raise TeacherFatal('context image reference failed',
                [{'code': 'context_image_unavailable', 'fatal': True, 'error_type': type(exc).__name__}]) from exc

    def append_packet(self, brain, text, images, intro=None):
        selected = self.runtime.cfg.get('review', {}).get('teacher', {}).get('context_policy')
        if isinstance(selected, dict) and selected.get('policy') == 'reset-policy':
            from .retained_context import static_text
            from .semantic_refs import node_text
            from .state_refs import state_text
            text = state_text(brain.conversation, static_text(brain.conversation, node_text(brain.conversation, text)))
        references = self.reference_images(images)
        if getattr(brain, 'cfg', {}).get('api') in {'anthropic_messages', 'claude_code'}:
            references = [{**item, '_context_encoded_size': self.image_refs.entries[item['image_url']]['encoded_size']}
                          for item in references]
        if intro is None:
            brain.conversation.add_packet(text, references)
        else:
            brain.conversation.add_packet(text, references, intro)
        self.attribution.packet(text, references)
        if intro:
            self.attribution.add('context_controller', intro)

    def materialize(self, body):
        try:
            return self.image_refs.materialize(body)
        except (OSError, ValueError, KeyError) as exc:
            from oeh_policy.teacher import TeacherFatal
            raise TeacherFatal('context image resolution failed',
                [{'code': 'context_image_unavailable', 'fatal': True, 'error_type': type(exc).__name__}]) from exc


class BaseContextController(ContextRecords):
    policy = "base-policy"
    manages_legacy_history = False

    def __init__(self, runtime):
        self.runtime = runtime
        self.spatial_events = SpatialEvents()
        self.replies = []
        self.evidence = None
        self.delivered_revision = None
        self.requires_recovery = False
        self.discard_response = False
        self.thread_id = None
        self.prepared_delivery = None
        self.recovery_notice = None
        from .data_fetcher import DataFetcher
        self.fetcher = DataFetcher(runtime)
        self.fetched_turn = None

    async def add_observation(self, brain, packet, images, intro=None, *, include_images=True):
        """Preserve the existing projection; separate routing/images from execution state."""
        self.fetched_turn = await self.fetcher.fetch(packet['request_id'])
        packet = self._turn_packet(self.fetched_turn)
        images, meta, missing = self._scene_images(self.fetched_turn)
        visible = state_context.observation_packet(packet)
        if packet.get("scene_frame"):
            packet['scene_frame']['images'] = meta
            if missing:
                packet['scene_frame']['missing_images'] = missing
            visible = {k: v for k, v in visible.items() if k not in {"images", "scene_frame"}}
            visible["stmem_scene_frame"] = self.model_view('scene-frame')(packet["scene_frame"])
        self.append_packet(brain, json.dumps(visible, separators=(",", ":")), images if include_images else [], intro)

    def _turn_packet(self, fetched):
        packet = copy.deepcopy(fetched['packet'])
        scene = (fetched.get('scene_frame') or {}).get('snapshot')
        if scene:
            packet['scene_frame'] = {'frame_id': scene['frame_id'], 'sim_time': scene['sim_time'], 'images': []}
        return packet

    def _scene_images(self, fetched):
        """The turn's scene images: (image items, their metadata, the missing images).

        The materialization is the context.views view `frame-manifest` (model_view), resolved when the turn's Memory scene
        frame has a snapshot; the archive directory, k and the camera limit are this controller's."""
        manifest = fetched.get('scene_frame')
        if not manifest or manifest.get('snapshot') is None:
            return [], [], []
        materialize_scene_frame = self.model_view('frame-manifest')
        scene = materialize_scene_frame(manifest,
            output_directory=self.runtime.output / 'teacher' / 'scene-images',
            k=self.runtime.cfg.get('review', {}).get('teacher', {}).get('image_downsample_k', 4), limit=3)
        return scene.pop('_image_items', []), scene['images'], scene.get('missing_images', [])

    def memory_status(self, fetched):
        """Surface degraded evidence without replaying history or normal metadata."""
        degraded = {}
        for name, metadata in fetched['modules'].items():
            availability = metadata.get('availability') or {}
            # Empty ActionHistory and disabled SemMem/STMem are normal, not failures.
            failed = availability.get('status') not in {None, 'available', 'ok', 'not_observed'}
            perception_failed = metadata.get('perception') == 'unavailable'
            operations = availability.get('operations', {})
            operation_failed = any(value.get('status') not in {None, 'available', 'ok', 'not_observed'}
                                   for value in operations.values() if isinstance(value, dict))
            enabled = name not in {'stmem', 'semmem'} or bool(self.runtime.cfg.get(name))
            if name == 'semmem' and self.runtime.cfg.get('semmem', {}).get('policy') == 'base-policy':
                enabled = False
            if not (enabled and (operation_failed or perception_failed or failed)):
                continue
            degraded[name] = copy.deepcopy(metadata)
        return degraded

    async def spatial_context(self, packet):
        if self.fetched_turn is None or self.fetched_turn['packet']['request_id'] != packet['request_id']:
            self.fetched_turn = await self.fetcher.fetch(packet['request_id'])
        return copy.deepcopy(self.fetched_turn['spatial'])

    async def prepare_turn(self, brain, packet, *, pruned=None):
        """Append notifications, queued replies, independent state and semantic plan once per call.

        Failed calls retain these items in the transport conversation. Only a successful
        create advances the delivered tree revision. This never clears conversation history.
        """
        runtime = self.runtime
        self.fetched_turn = await self.fetcher.fetch(packet['request_id'])
        fetched = self.fetched_turn
        packet = self._turn_packet(fetched)
        tree = fetched['semantic']
        revision = tree['revision'] if tree else None
        memory_mode = True
        full = bool(memory_mode and (self.requires_recovery or pruned or
            (tree and fetched["semantic_restored"] and self.delivered_revision is None)))
        self.discard_response = False
        self.prepared_delivery = {"full": full, "revision": revision}
        if full:
            # Compaction can reuse a conversation object while losing its definitions.
            brain.conversation._context_semantic_definitions = {}
            brain.conversation._context_semantic_views = {}
            brain.conversation._context_state_definitions = {}
            brain.conversation._context_state_identities = {}
            # Keep sequence monotonic on same-thread recovery: old anchors may
            # still exist. A genuinely new conversation starts at zero.
            if getattr(brain.conversation, '_context_prepared_once', False):
                brain.conversation._context_static_definitions = {}
            runtime.context_recovery_pending = True
            self.spatial_events = SpatialEvents()  # A compacted model needs unchanged current entities again.
        notification = None
        if runtime.cfg.get("stmem"):
            raw = fetched["spatial"]
            notification = self.spatial_events.notify(raw, brain.working_set,
                packet.get("observation_id", packet["request_id"]))
            if notification is not None:
                self.append_packet(brain, json.dumps({"stmem_notification": notification}, separators=(",", ":")), [])
                runtime.emit("stmem_notification", notification)
        for response, images in self.replies:
            self.append_packet(brain, json.dumps(response), images)
        self.replies = []
        if memory_mode:
            # A restored tree may retain the original public TaskSpec when this packet omits it.
            # The state adapter itself does not depend on SemMem or infer any task rules.
            state_packet = packet
            if full and packet.get("task_context") is None:
                task_context = fetched["task_background"].get("task_context")
                if task_context is not None:
                    state_packet = {**state_packet, "task_context": task_context}
            if full and "task_notes" not in packet and "task_notes" in fetched["task_background"]:
                state_packet = {**state_packet, "task_notes": copy.deepcopy(fetched["task_background"]["task_notes"])}
            if packet.get("task_spec") is None and tree is not None:
                state_packet = {**state_packet, "task_spec": copy.deepcopy(tree["task_spec"])}
            package = {"state_context": state_context.model_context(runtime, state_packet, machine_state=fetched["machine_state"])}
            degraded = self.memory_status(fetched)
            if degraded:
                package['memory_status'] = {'modules': degraded,
                    'scope': 'Memory availability only; not robot execution failure or retry authorization.'}
            if full:
                package["context_recovery"] = copy.deepcopy(self.recovery_notice) if self.recovery_notice else {
                    "reason": "checkpoint_or_requested_recovery", "previous_response_not_executed": False}
            if runtime.cfg.get("semmem"):
                # The context.views views `observation-evidence` and `semantic-snapshot` (model_view): the evidence slot
                # this controller keeps for the call's task-tree updates, and the semantic plan it delivers.
                evidence_slot = self.model_view('observation-evidence')
                semantic_snapshot = self.model_view('semantic-snapshot')
                self.evidence = copy.deepcopy(evidence_slot(runtime, packet, fetched=fetched))
                context = semantic_snapshot(runtime, packet, full=full,
                    include_partial=tree is not None and self.delivered_revision != revision,
                    evidence=self.evidence, fetched=fetched)
                if hasattr(self, "_seed_plan_snapshot"):
                    from .reset_seed import current_plan
                    context = current_plan(context, self._seed_plan_snapshot)
                package["semantic_context"] = context
                runtime.emit("task_tree_context", {"revision": revision,
                    "full_tree": full, "partial_tree": "partial_tree" in context})
            recovery_images = []
            if full:
                recovery_images, image_meta, missing = self._scene_images(fetched)
                if packet.get('scene_frame'):
                    package['stmem_scene_frame'] = self.model_view('scene-frame')({**packet['scene_frame'],
                        'images': image_meta, **({'missing_images': missing} if missing else {})})
            self.append_packet(brain, json.dumps(package, separators=(",", ":")), recovery_images)
            brain.conversation._context_prepared_once = True
        return notification

    def add_feedback(self, brain, value):
        """Present runtime validation/admission feedback in the same conversation."""
        brain.conversation.add_error(json.dumps(value))
        self.attribution.add('context_controller', value)

    def add_legacy_query_reply(self, brain, packet, result, images, projection):
        """Preserve the legacy spatial-query reply and size bound without an extra call.

        The bounded snapshot is the context.views view `spatial-snapshot` (model_view), resolved when a projection is set."""
        if projection:
            spatial_context = self.model_view('spatial-snapshot')
            if "spatial_context" in result:
                packet["spatial_context"] = spatial_context(result.pop("spatial_context"),
                    max_entities=projection["context_max_entities"], max_chars=projection["context_max_chars"])
            reply = json.dumps({"memory_result": result, "no_execution": True})
            if len(reply) > projection["context_max_chars"]:
                reply = json.dumps({"memory_result": {"status": "result_too_large",
                    "hint": "Use a smaller snapshot limit and paginate next_offset, or query one entity"}, "no_execution": True})
                images = []
        else:
            reply = json.dumps({"spatial_context": packet["spatial_context"], "memory_result": result, "no_execution": True})
        if images:
            self.append_packet(brain, reply, images)
        else:
            brain.conversation.add_error(reply)
            self.attribution.packet(reply, [])

    def on_delivery(self, data):
        """A successful transport call acknowledges delivery; context loss gates its action."""
        tree = (self.fetched_turn or {}).get("semantic")
        memory_mode = True
        if not memory_mode:
            return
        self.requires_recovery = False
        self.runtime.context_recovery_pending = False
        self.recovery_notice = None
        if self.prepared_delivery:
            self.delivered_revision = self.prepared_delivery["revision"]
            if self.prepared_delivery["full"]:
                self.runtime.emit("context_recovery_delivered", dict(self.prepared_delivery))
        codex = data.get("codex") or {}
        thread_id = codex.get("thread_id")
        lost = any(item.get("event") == "thread/compacted" or item.get("item") == "contextCompaction"
                   for item in codex.get("native_items", []) if isinstance(item, dict))
        lost = lost or bool(self.thread_id and thread_id and self.thread_id != thread_id)
        if thread_id:
            self.thread_id = thread_id
        if lost:
            self.attribution.retention = 'provider_context_changed_size_unknown'
            self.requires_recovery = self.discard_response = True
            self.runtime.context_recovery_pending = True
            self.recovery_notice = {"reason": "provider_context_changed", "previous_response_not_executed": True}
            event = {"revision": tree["revision"] if tree else None, "reason": "provider_context_changed"}
            self.runtime.emit("context_recovery_required", event)
            if tree:
                self.runtime.emit("task_tree_recovery_required", event)


class _NoAttribution:
    """Review counts no module tokens and writes no attribution events, as the gen72 Review."""
    def add(self, module, value):
        return None

    def packet(self, text, images):
        return None

    def before_call(self, brain, packet):
        return None

    def model_result(self, brain, data, packet):
        return None

    def record_module_call(self, module, call_index, usage, *, decision=None):
        return None


class ZeroContextController(ContextRecords):
    """Original non-memory delivery: conversation and task state, no memory machinery.

    Selected by the established non-memory runtime mode, not semmem.policy.
    Original explicitly configured input projection/reset/budgets remain teacher-owned.
    """
    policy = "zero-policy"
    manages_legacy_history = True
    requires_recovery = False
    discard_response = False
    evidence = None
    replies = ()
    attribution = _NoAttribution()

    def __init__(self, runtime):
        self.runtime = runtime

    def reference_images(self, images):
        return images  # delivered as they are: no image reference store

    def append_packet(self, brain, text, images, intro=None):
        brain.conversation.add_packet(text, images, intro)

    def materialize(self, body):
        return body

    async def add_observation(self, brain, packet, images, intro=None):
        if brain.cfg.get("input_context"):
            from oeh_policy.context.input_context import packet as project_packet
            visible = project_packet(packet, self.runtime.method.limits["student_max_steps"])
            # G7: the first packet's task_notes survive the bounded projection; absent notes, nothing changes.
            if "task_notes" in packet:
                visible = {**visible, "task_notes": copy.deepcopy(packet["task_notes"])}
        else:
            visible = packet
        self.append_packet(brain, json.dumps(visible, separators=(",", ":")), images, intro)

    async def prepare_turn(self, brain, packet, *, pruned=None):
        return None

    def on_delivery(self, data):
        return None

    def add_feedback(self, brain, value):
        brain.conversation.add_error(json.dumps(value))
        self.attribution.add('context_controller', value)
