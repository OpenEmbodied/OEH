"""Deterministic staged seed from committed snapshots and bounded selections."""
import copy
import json
import math
from types import SimpleNamespace
from .context_controller import BaseContextController
from .memory_routes import memory_access


def _sim_time(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


async def execution_window(runtime, start_time_s=None):
    """A model may retain earlier execution, never discard the current node's residence."""
    envelope = await memory_access(runtime).read_snapshot('semmem')
    tree = envelope.get('snapshot') or {}
    queues = tree.get('queues', [])
    node_id = queues[-1]['node_ids'][0] if queues and queues[-1].get('node_ids') else None
    node = tree.get('nodes', {}).get(node_id, {})
    entry = tree.get('current_leaf_entry') or {}
    floor = _sim_time(entry.get('sim_time_s')) if entry.get('node_id') == node_id else None
    basis = 'current_node_entry'
    if floor is None:
        floor = _sim_time(node.get('start_time_s'))
        basis = 'earlier_node_lifecycle_fallback' if floor is not None else 'unknown_keep_all'
    if start_time_s is not None:
        requested = _sim_time(start_time_s)
        if requested is None:
            raise ValueError('execution_history_start_time_s must be finite nonnegative simulation seconds or null')
        if (floor is not None and requested > floor) or (floor is None and requested > 0):
            raise ValueError('execution history start cannot be later than current node entry; use null or an earlier time')
    return {'time_domain': 'episode_simulation_seconds', 'current_node_id': node_id,
            'semantic_revision': tree.get('revision'),
            'current_node_start_time_s': floor, 'start_basis': basis,
            'requested_start_time_s': start_time_s, 'start_time_s': floor if start_time_s is None else start_time_s,
            'unknown_time_policy': 'retain_with_coverage_exception',
            'chunk_boundary_policy': 'whole_confirmed_chunk_no_invented_row_times'}


async def action_evidence(runtime, *, start_time_s=None):
    api = memory_access(runtime)
    window = await execution_window(runtime, start_time_s)
    envelope = await api.read_snapshot('action_history')
    last = envelope.get('snapshot')
    cutoff = last['sequence'] if last else -1
    latest = {}
    admissions = {}
    terminal = set()
    terminal_rows = {}
    receipts = []
    known_interruptions = []
    uncorrelated = []
    unknown_interruptions = []
    offset = 0
    while cutoff >= 0:
        page = await api.query('action_history', {'offset': offset, 'limit': 128})
        for row in page['records']:
            if row['sequence'] > cutoff:
                continue
            stage = row['stage']
            if stage in ('receipt', 'admitted', 'interrupted'):
                latest[stage] = row
            evidence = row.get('evidence', {})
            identity = (row.get('request_id'), evidence.get('exec_id'))
            if stage in ('receipt', 'admitted', 'interrupted') and (not identity[0] or not identity[1]):
                uncorrelated.append(row)
            if stage == 'interrupted':
                (known_interruptions if evidence.get('actual_receipt_known') is True else unknown_interruptions).append(row)
            if stage == 'admitted':
                admissions[identity] = row
            elif stage == 'receipt' or stage == 'interrupted' and evidence.get('actual_receipt_known') is True:
                terminal.add(identity)
                terminal_rows[identity] = row
            if stage == 'receipt':
                receipts.append(row)
        next_offset = page.get('next_offset')
        if next_offset is None or not page['records'] or page['records'][-1]['sequence'] >= cutoff:
            break
        if next_offset <= offset:
            raise ValueError('non-advancing ActionHistory pagination')
        offset = next_offset
    if (await api.read_snapshot('action_history')) != envelope:
        raise ValueError('ActionHistory changed during seed preparation')
    if await execution_window(runtime, start_time_s) != window:
        raise ValueError('execution history node window changed during preparation')
    receipt_ids = {(row.get('request_id'), row.get('evidence', {}).get('exec_id')) for row in receipts}
    missing_archived_receipts = []
    for row in known_interruptions:
        evidence = row.get('evidence', {})
        identity = (row.get('request_id'), evidence.get('exec_id'))
        if identity in receipt_ids:
            continue
        receipt = evidence.get('receipt')
        count = receipt.get('executed_steps') if isinstance(receipt, dict) else None
        if type(count) is int and count >= 0:
            # A real embedded receipt is usable; the boolean alone never supplies rows/count.
            receipts.append(row)
            receipt_ids.add(identity)
            latest.setdefault('receipt', row)
        else:
            missing_archived_receipts.append({**row, 'coverage_issue': 'known_runtime_receipt_not_archived'})
    receipts.sort(key=lambda row: row['sequence'])
    selected = []
    unknown_times = []
    boundary_chunks = []
    unknown_boundaries = []
    for row in receipts:
        at = _sim_time(row.get('time_s'))
        start = window['start_time_s']
        if at is not None and start is not None and at < start:
            continue
        evidence = row.get('evidence', {})
        identity = (row.get('request_id'), evidence.get('exec_id'))
        admission = admissions.get(identity, {})
        admitted_at = _sim_time(admission.get('time_s'))
        crosses = (None if start is not None and admitted_at is None else
                   start is not None and admitted_at is not None and admitted_at < start and (at is None or at >= start))
        if crosses is None:
            unknown_boundaries.append(row['sequence'])
        if at is None:
            unknown_times.append(row['sequence'])
        if crosses:
            boundary_chunks.append(row['sequence'])
        actual = {key: copy.deepcopy(evidence[key]) for key in
                  ('exec_id', 'mode', 'source', 'receipt', 'acknowledged_rows') if key in evidence}
        receipt = actual.get('receipt')
        count = receipt.get('executed_steps') if isinstance(receipt, dict) else None
        count_known = type(count) is int and count >= 0
        raw_rows = actual.get('acknowledged_rows')
        rows_known = count_known and (count == 0 or isinstance(raw_rows, list) and len(raw_rows) >= count)
        if count_known and isinstance(raw_rows, list):
            actual['acknowledged_rows'] = raw_rows[:count]
        else:
            actual.pop('acknowledged_rows', None)
        selected.append({'sequence': row['sequence'], 'stage': 'receipt', 'request_id': row.get('request_id'),
                         'time_s': at, 'source_stage': row['stage'], 'evidence': actual,
                         'coverage': {'time_unknown': at is None, 'overlaps_start_boundary': crosses,
                                      'row_times_available': False, 'acknowledged_rows_available': rows_known,
                                      'acknowledged_rows_recorded': len(actual.get('acknowledged_rows', [])),
                                      'executed_steps_recorded': count if count_known else None, 'effect_verified': False}})
    window.update(cutoff_sequence=cutoff, retained_receipt_count=len(selected),
                  unknown_time_receipt_sequences=unknown_times, boundary_chunk_sequences=boundary_chunks,
                  unknown_boundary_receipt_sequences=unknown_boundaries,
                  time_scope='receipt record time, not per-row execution or object effect time',
                  scope='acknowledged_execution_commands_not_object_effects; no historical candidates or admitted proposals')
    return {'cutoff': cutoff, 'records': selected, 'window': window,
            'missing_stages': [stage for stage in ('receipt', 'admitted', 'interrupted') if stage not in latest],
            'uncorrelated_executions': uncorrelated + [row for identity, row in terminal_rows.items() if identity not in admissions],
            'unresolved_admissions': [row for key, row in admissions.items() if key not in terminal],
            'unknown_interruptions': [row for row in unknown_interruptions if (row.get('request_id'), row.get('evidence', {}).get('exec_id')) not in terminal] + missing_archived_receipts,
            'availability': envelope.get('availability')}


def current_plan(view, snapshot):
    """Only remove proven retired subgoals from the model view; keep Events intact."""
    nodes = (snapshot or {}).get('nodes', {})
    retired = set()
    for node in nodes.values():
        if node.get('event_type') == 'failed_replan':
            retired.update(node.get('removed_queue', []))
            if node.get('failed_node_id'):
                retired.add(node['failed_node_id'])
    pending = list(retired)
    while pending:
        for child in nodes.get(pending.pop(), {}).get('children', []):
            if child not in retired:
                retired.add(child); pending.append(child)
    retired = {nid for nid in retired if nodes.get(nid, {}).get('kind') == 'subgoal'}
    result = copy.deepcopy(view)
    if result.get('current_node_id') in retired:
        raise ValueError('retired subgoal is still current')
    for field in ('TaskTree', 'TaskQueues', 'partial_tree'):
        if field in result:
            result[field] = [[node for node in row if node.get('node_id') not in retired] for row in result[field]]
            for row in result[field]:
                for node in row:
                    if 'children' in node:
                        node['children'] = [nid for nid in node['children'] if nid not in retired]
                        node['child_count'] = len(node['children'])
    return result


class FrozenFetcher:
    def __init__(self, fetched):
        self.fetched = copy.deepcopy(fetched)

    async def fetch(self, request_id):
        if request_id != self.fetched['packet']['request_id']:
            raise ValueError('seed request mismatch')
        return copy.deepcopy(self.fetched)


async def build(controller, brain, packet, receipt, *, carry_pending=False, recovery_notice=None):
    from ..teacher import make_conversation
    from .retained_context import recent_interaction, coverage
    fetched = await controller.fetcher.fetch(packet['request_id'])
    history = await action_evidence(controller.runtime, start_time_s=receipt.get('execution_history_start_time_s'))
    if history['unresolved_admissions'] or history['unknown_interruptions'] or history['uncorrelated_executions']:
        raise ValueError('execution receipt is unknown')
    if fetched['packet'].get('previous_result') and 'receipt' in history['missing_stages']:
        raise ValueError('previous execution lacks an archived receipt')
    staged = BaseContextController(controller.runtime)
    staged.fetcher = FrozenFetcher(fetched)
    staged._image_refs = controller.image_refs
    # Post-motion reset may piggyback on a normal response. Keep every queued
    # auxiliary result/image in the new thread rather than forcing a delivery-only call.
    staged.replies = copy.deepcopy(controller.replies)
    staged.requires_recovery = True
    staged._seed_plan_snapshot = fetched['semantic']
    staged.recovery_notice = (copy.deepcopy(recovery_notice) if recovery_notice is not None else
        {'reason': 'stage_reset', 'previous_response_not_executed': False})
    conversation = make_conversation(brain.cfg, controller.runtime.episode_id, brain.prompt, brain.tool, brain.views)
    shadow = SimpleNamespace(cfg=brain.cfg, conversation=conversation, working_set=brain.working_set)
    staged.append_packet(shadow, json.dumps({'context_reset_receipt': receipt}), [], intro=True)
    prior_gate = controller.runtime.context_recovery_pending
    try:
        await staged.prepare_turn(shadow, packet)
    finally:
        del staged._seed_plan_snapshot
        controller.runtime.context_recovery_pending = prior_gate
    images, _, missing = staged._scene_images(fetched)
    if missing or len(images) != brain.views:
        raise ValueError('seed requires every current camera')
    if carry_pending:
        # Only replace not-yet-submitted routing/current-camera input that this
        # seed reconstructs. Any other pending text/image keeps the old thread:
        # never silently drop undelivered feedback or query evidence.
        from .state_context import ROUTING_FIELDS
        current_images = {v['image_url'] for v in controller.reference_images(images)}
        allowed = ROUTING_FIELDS | {'images', 'scene_frame', 'stmem_scene_frame'}
        for item in brain.conversation.pending:
            if item.get('type') == 'image' and item.get('url') in current_images:
                continue
            if item.get('type') == 'text':
                try:
                    value = json.loads(item['text'])
                except (ValueError, KeyError):
                    value = None
                if (isinstance(value, dict) and set(value) <= allowed
                        and value.get('request_id') == packet['request_id']
                        and value.get('observation_id') == packet.get('observation_id')):
                    continue
            raise ValueError('undelivered input is not covered by the new snapshot; reset deferred')
    if staged.memory_status(fetched):
        raise ValueError('Memory has unresolved failures')
    # The full read-only spatial baseline includes unchanged entities, without
    # confusing last_complete with current geometry. Working-set is a claim.
    staged.append_packet(shadow, json.dumps({'stmem_current': fetched['spatial'],
        'working_set': brain.working_set, 'execution_evidence': history}), [])
    recent = recent_interaction(controller.stage_recent(),
                                getattr(brain.conversation, '_context_static_definitions', {}),
                                getattr(brain.conversation, '_context_semantic_definitions', {}),
                                getattr(brain.conversation, '_context_state_definitions', {}))
    retained = coverage(recent, history, fetched['packet'])
    staged.append_packet(shadow, json.dumps({'context_retention': retained}), [])
    if recent:
        staged.append_packet(shadow, json.dumps({'historical_interaction': recent}), [])
        for entry in recent.get('records', []):
            result = entry.get('payload', {}).get('result')
            for image in result.get('_image_items', []) if isinstance(result, dict) else []:
                staged.append_packet(shadow, json.dumps({'historical_image_source': entry['sequence']}), [image])
    if controller.stage_errors:
        staged.append_packet(shadow, json.dumps({'unresolved_feedback': list(controller.stage_errors.values())}), [])
    selection = {'snapshot_modules': fetched['modules'], 'history_cutoff': history['cutoff'],
                 'record_cutoff': len(controller.stage_records.rows) - 1,
                 'context_retention': retained,
                 'included': ['current_state', 'current_cameras_once', 'complete_spatial_baseline',
                              'current_plan', 'executed_receipts_in_node_window', 'last_noncontrol_interaction', 'unresolved_feedback'],
                 'excluded': ['older_conversation', 'older_candidates', 'older_images_except_recent_reply_images'],
                 'historical_interaction_call_id': recent.get('call_id') if recent else None}
    return staged, conversation, fetched, history, selection
