"""Opt-in, once-only NEW-process reconstruction after a typed stream failure.

Never replays the old provider request or performs a robot/Memory action. The
ordinary Context delivery and Kernel admission paths validate the NEW answer.
Unknown provider usage remains unknown; enforced budgets refuse this v1 path.
"""
from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from ..contracts import digest, encoded, plain, file_digest
from ..codex_teacher import CodexClient, public_turn_delivery, usage_delta
from ..gateway import ExecutionGate
from . import reset_seed
from .interaction_records import encoded as context_encoded
from .reset_capacity import estimate, exceeds_capacity
from .retained_context import recent_interaction

PREFIX = 'provider_reconstruction_'


class Refused(ValueError):
    pass


def enabled(cfg):
    value = cfg.get('review', {}).get('provider_reconstruction')
    return isinstance(value, dict) and value.get('enabled') is True


def validate_config(cfg):
    value = cfg.get('review', {}).get('provider_reconstruction')
    if value is None or value is False:
        return
    if not isinstance(value, dict) or set(value) != {'enabled', 'max_rebuilds', 'cli_sha256'}:
        raise ValueError('provider_reconstruction requires explicit enabled/max_rebuilds/cli_sha256')
    if type(value['enabled']) is not bool or type(value['max_rebuilds']) is not int or value['max_rebuilds'] != 1:
        raise ValueError('provider_reconstruction v1 permits exactly one durable rebuild')
    pin = value['cli_sha256']
    if not isinstance(pin, str) or len(pin) != 64 or any(x not in '0123456789abcdef' for x in pin):
        raise ValueError('provider_reconstruction requires an exact CLI executable SHA')
    if value['enabled']:
        from .config import reset_settings
        teacher = cfg['review']['teacher']
        settings = reset_settings(teacher)
        if (cfg.get('mode') != 'planner' or cfg.get('benchmark', 'robodojo') != 'robodojo'
                or teacher.get('api') != 'codex_app_server' or teacher.get('channel', 'python') != 'python'
                or teacher.get('max_attempts') != 1 or not cfg['review'].get('idle_wait')
                or not settings or settings.get('strategy') != 'stage-reset-v1'):
            raise ValueError('provider_reconstruction requires planner/Codex/staged reset/one attempt/WAIT')


def delivery(error):
    errors = getattr(error, 'errors', ())
    if len(errors) != 1 or not isinstance(errors[0], dict):
        raise Refused('one structured provider failure required')
    e = errors[0]
    d = public_turn_delivery(e.get('turn_delivery'))
    if (e.get('type') != 'codex_turn_failed' or e.get('code') != 'responseStreamDisconnected'
            or type(e.get('attempt')) is not int or e.get('attempt') != 1 or e.get('retry') is not False or not d
            or d['start_acknowledged'] is not True or d['matching_terminal'] is not True
            or d['terminal_thread_matches'] is not True or d['local_result_delivered'] is not False
            or d['terminal_type'] != 'turn/completed' or d['terminal_status'] != 'failed'
            or d['terminal_error_code'] != 'responseStreamDisconnected'
            or not isinstance(d['thread_id'], str) or not d['thread_id']
            or not isinstance(d['turn_id'], str) or not d['turn_id']
            or d['thread_id'] != d['terminal_thread_id'] or d['turn_id'] != d['terminal_turn_id']):
        raise Refused('not a matching accepted typed disconnected terminal without local return')
    return d


def process_identity(client, cli_sha256):
    server = client.server
    process = server.process if server is not None else None
    if process is None or process.poll() is not None:
        raise Refused('live owned transport process required')
    executable = Path('/proc')/str(process.pid)/'exe'
    if not executable.exists() or file_digest(executable) != cli_sha256:
        raise Refused('actual Linux app-server executable differs from pinned classifier')
    return dict(pid=process.pid, executable_sha256=cli_sha256,
                queue_instance=id(server.incoming), server_instance=id(server))


def raw_boundary(runtime, packet):
    from ..planner import stamp
    gate = runtime.gate
    if not isinstance(gate, ExecutionGate):
        raise Refused('actual Native ExecutionGate required')
    if (gate.native_step_limit != runtime.cfg['native_step_limit']
            or gate.step >= gate.native_step_limit
            or gate.deadline is not None and time.monotonic() >= gate.deadline):
        raise Refused('existing Native cap or execution deadline exhausted/inconsistent')
    ready = getattr(runtime, 'planner_observation_ready', None)
    if (not isinstance(gate, ExecutionGate) or runtime.closed or runtime.review.shutdown
            or runtime.review.fatal or gate.stopped or gate.pending is not None or gate.inflight is not None
            or getattr(runtime, 'executing', None) is not None
            or not runtime.review.window.is_set() or runtime.review.closed(packet['request_id'])
            or ready is None or not ready.is_set() or getattr(runtime, 'planner_observation_error', False)
            or runtime.observed_step != gate.step or runtime.planner_packet_stamp != stamp(runtime)
            or not getattr(runtime, 'provider_reconstruction_wait_confirmed', False)):
        raise Refused('Runtime/WAIT/Native/observation boundary is not known and open')
    groups = {}
    for name, kind in (('admission', 'oeh_admission'), ('authorization', 'native_action_authorized'),
                       ('receipt', 'oeh_receipt'), ('executed', 'action_executed')):
        values = [r['payload'] for r in runtime.events if r['kind'] == kind]
        indexed = {r['trace_id']: r for r in values}
        if len(indexed) != len(values):
            raise Refused('duplicate Native trace')
        groups[name] = indexed
    traces = set(groups['authorization'])
    if len(traces) != gate.step or any(set(g) != traces for g in groups.values()):
        raise Refused('unused admission or unknown/partial Native delivery')
    for trace in traces:
        if not (groups['admission'][trace]['proposed_action_sha256']
                == groups['authorization'][trace]['action_sha256']
                == groups['receipt'][trace]['executed_action_sha256']
                == groups['executed'][trace]['sha256'] == digest(groups['executed'][trace]['action'])):
            raise Refused('Native command/receipt hashes disagree')
    return dict(native_step=gate.step, observation_stamp=list(stamp(runtime)),
        trace_actions=sorted([[t, groups['authorization'][t]['action_sha256']] for t in traces]),
        native_return_scope='mandatory NativeGateway matching post-observation receipt; not object success')


async def checkpoint(controller, packet):
    runtime = controller.runtime
    if digest(runtime.cfg) != runtime.identity['configuration_sha256']:
        raise Refused('frozen Runtime configuration changed')
    boundary = raw_boundary(runtime, packet)
    if controller.stage_pending_operations:
        raise Refused('auxiliary commit is still pending')
    tree = getattr(runtime, 'task_tree', None)
    if tree is not None and any(a.get('status') == 'result_unknown' for a in tree.state.get('attempts', {}).values()):
        raise Refused('TaskTree has an unresolved execution attempt, not merely an unfinished goal')
    if getattr(runtime, 'context_record_errors', None) or getattr(runtime, 'memory_record_errors', None):
        raise Refused('commit journal has unresolved errors')
    start = await inherited_execution_start(controller)
    history = await reset_seed.action_evidence(runtime, start_time_s=start)
    if history['unresolved_admissions'] or history['unknown_interruptions'] or history['uncorrelated_executions']:
        raise Refused('ActionHistory contains unknown or uncorrelated execution')
    fetched = await controller.fetcher.fetch(packet['request_id'])
    if raw_boundary(runtime, packet) != boundary:
        raise Refused('Native boundary advanced while taking committed snapshots')
    return dict(boundary=boundary, fetched_sha256=digest(fetched), history_sha256=digest(history),
        configuration_sha256=runtime.identity['configuration_sha256'], episode_id=runtime.episode_id,
        context_epoch=controller.generation,
        execution_history_start_time_s=start,
        prior_retention_sha256=digest(controller.stage_context_retention),
        pending_after_action_sha256=digest(getattr(runtime.teacher, '_after_action_pending', None)),
        candidate_sha256=digest(getattr(runtime, 'planner_candidate', None))), fetched, history


async def inherited_execution_start(controller):
    """Keep the current committed selection; broaden only for the leaf floor."""
    previous = (controller.stage_context_retention or {}).get('execution_evidence', {})
    requested = previous.get('requested_start_time_s')
    if requested is None:
        return None
    if reset_seed._sim_time(requested) is None:
        raise Refused('previous committed retention window is invalid')
    current = await reset_seed.execution_window(controller.runtime)
    floor = current['current_node_start_time_s']
    return min(requested, floor if floor is not None else 0.)


def pending_projection(brain):
    """Dated, expanded public INPUT evidence, never old answer or live action."""
    records, images = [], []
    for i, item in enumerate(brain.conversation.pending):
        if item.get('type') == 'image':
            images.append({'image_url': item['url']})
        elif item.get('type') == 'text':
            try:
                value = json.loads(item['text'])
            except ValueError:
                value = item['text']
            records.append(dict(kind='unconfirmed_public_input', sequence=i,
                                payload={'input': value, 'not_an_action_or_delivered_answer': True}))
        else:
            raise Refused('unknown pending transport input type')
    recent = recent_interaction({'records': records, 'scope': 'historical_unconfirmed_public_input_only'},
        getattr(brain.conversation, '_context_static_definitions', {}),
        getattr(brain.conversation, '_context_semantic_definitions', {}),
        getattr(brain.conversation, '_context_state_definitions', {}))
    return recent, images


@dataclass
class Transition:
    transaction_id: str
    old_submission: dict
    failed_delivery: dict
    checkpoint: dict
    policy_sha256: str
    phase: str = 'reserved'
    new_client: object = None
    new_identity: dict | None = None
    submission_id: str | None = None


def log(controller, tx, phase, **details):
    controller.stage_log(PREFIX+phase, dict(transaction_id=tx.transaction_id,
        policy_sha256=tx.policy_sha256, previous_phase=tx.phase, phase=phase, **details))
    tx.phase = phase


async def maybe_reconstruct(brain, packet, error, *, usage_before, failed_submission_id):
    runtime, c = brain.runtime, brain.context_controller
    if not enabled(runtime.cfg):
        return False
    settings = runtime.cfg['review']['provider_reconstruction']
    tx = None
    new_client = None
    preflight_worker = None
    try:
        validate_config(runtime.cfg)
        d = delivery(error)
        if (runtime.cfg['review'].get('llm_token_budget') is not None or brain.input_ledger is not None
                or (brain.cfg.get('input_context') or {}).get('enforce_budget', False)):
            raise Refused('unknown provider output has no proved upper bound under an enforced budget')
        if (not c.staged or not c.broken or c.stage_phase != 'unknown' or not c.stage_submission
                or c.stage_submission['submission_id'] != failed_submission_id):
            raise Refused('failure is not the sole submitted staged call')
        old = brain.client
        if (type(old) is not CodexClient or old.closed.is_set() or old.thread_id != d['thread_id']
                or public_turn_delivery(getattr(old, '_turn_delivery', None)) != d):
            raise Refused('exact live Codex transport/failed thread required')
        old_identity = process_identity(old, settings['cli_sha256'])
        current, fetched, history = await checkpoint(c, packet)
        from ..planner_python_cells import retire
        retire(brain, 'provider_reconstruction', require_known=True)
        prior = c.stage_records.read()
        reserved = [r for r in prior if r['kind'] == PREFIX+'reserved']
        if reserved or getattr(c, '_provider_reconstruction', None) is not None:
            raise Refused('durable one-rebuild allowance exhausted or uncertain')
        if c.settings.get('max_resets') is not None and c.generation >= c.settings['max_resets']:
            raise Refused('existing Context reset allowance exhausted')
        lower_usage = usage_delta(usage_before or {}, old.total or {})
        pending, pending_images = pending_projection(brain)
        old_submission = copy.deepcopy(c.stage_submission)
        tx = Transition(runtime.episode_id+':provider-rebuild:1', old_submission, d, current, digest(settings))
        log(c, tx, 'reserved', failed_submission=old_submission, turn_delivery=d, checkpoint=current,
            rebuild_count=1, unknown_provider_usage=True, known_usage_lower_bound=lower_usage,
            usage_scope='lower bound only; remaining input/output and actual cost are unknown',
            old_transport=old_identity, old_account_home_sha256=digest(old.accounts[old.account]),
            pending_input_sha256=digest(plain(brain.conversation.pending)), original_error_type=type(error).__name__)
        server = old.server
        await asyncio.to_thread(old.close)
        if server.process.poll() is None or not server._closed:
            raise Refused('old RPC/process not sealed')
        log(c, tx, 'old_sealed', old_process_exit=server.process.returncode,
            old_queue_retired=True, old_response_not_executed=True, provider_delivery_still_unknown=True)
        if await checkpoint(c, packet) != (current, fetched, history):
            raise Refused('committed source changed during old-process seal')
        notice = dict(reason='provider_stream_reconstruction', previous_response_not_executed=True,
            failed_submission_id=failed_submission_id, failed_thread_id=d['thread_id'], failed_turn_id=d['turn_id'],
            provider_delivery='unknown', provider_usage='unknown; known lower bound archived',
            scope='new provider request from committed Memory; no replay of old turn or actions')
        receipt = dict(old_epoch=c.generation, new_epoch=c.generation+1, request_id=packet['request_id'],
            reason='host_provider_stream_reconstruction', transaction_id=tx.transaction_id,
            execution_history_start_time_s=current['execution_history_start_time_s'],
            local_failed_response_not_executed=True)
        staged, conversation, seed_fetched, seed_history, selection = await reset_seed.build(
            c, brain, packet, receipt, recovery_notice=notice)
        if seed_fetched != fetched or seed_history != history:
            raise Refused('seed differs from committed checkpoint')
        shadow = SimpleNamespace(conversation=conversation, cfg=brain.cfg, working_set=brain.working_set)
        current_images, _, missing = staged._scene_images(seed_fetched)
        if missing:
            raise Refused('current seed camera unavailable')
        current_urls = {v['image_url'] for v in c.reference_images(current_images)}
        historical_images = [v for v in pending_images if v['image_url'] not in current_urls]
        if pending:
            staged.append_packet(shadow, json.dumps({'historical_unconfirmed_context_input': pending,
                'scope': 'dated input evidence only; not execution, old answer or a capability'}), historical_images)
        conversation.add_error(json.dumps({'context_control_state': {'epoch': c.generation+1, 'notice_delivered': False}}))
        capacity = estimate(c, brain, conversation.items, seed=True)
        body = conversation.body()
        if exceeds_capacity(c, capacity):
            raise Refused('reconstruction seed exceeds existing capacity')
        max_chars = brain.cfg.get('max_input_chars')
        if max_chars and len(json.dumps(c.materialize(body), separators=(',', ':'))) > max_chars:
            raise Refused('reconstruction seed exceeds existing character limit')
        package = dict(receipt=receipt, notice=notice, body=body, history=history, selection=selection,
                       capacity=capacity, checkpoint=current)
        seed_hash = hashlib.sha256(context_encoded(package)).hexdigest()
        log(c, tx, 'seed_prepared', package=package, seed_hash=seed_hash)
        new_client = CodexClient(copy.deepcopy(old.cfg), workdir=old.workdir, prompt=old.prompt,
            accounts=[old.accounts[old.account]], argv_prefix=copy.deepcopy(old.argv_prefix))
        new_client.logs_dir = runtime.output/'codex-logs'/('provider-rebuild-1')
        # Cancellation must not lose the worker while Rpc.__init__ is between
        # opening stderr and assigning a freshly spawned process to .server.
        preflight_worker = asyncio.create_task(asyncio.to_thread(new_client.preflight))
        await asyncio.shield(preflight_worker)
        new_identity = process_identity(new_client, settings['cli_sha256'])
        if (new_identity['pid'] == old_identity['pid'] or new_client.server.incoming is server.incoming
                or new_client.thread_id is not None or new_client.thread_ready):
            raise Refused('fresh process, queue and unopened thread required')
        if await checkpoint(c, packet) != (current, fetched, history):
            raise Refused('committed source changed before typed reconstruction commit')
        tx.new_client, tx.new_identity = new_client, new_identity
        log(c, tx, 'new_transport_ready', new_transport=new_identity, same_account_home=True)
        install(c, brain, tx, staged, conversation, body, seed_hash, history, receipt, selection, capacity)
        runtime.emit('provider_reconstruction_prepared', dict(transaction_id=tx.transaction_id,
            failed_submission_id=failed_submission_id, generation=c.generation, native_step=runtime.gate.step,
            old_response_not_executed=True, unknown_provider_usage=True, new_model_request_required=True))
        return True
    except BaseException as exc:
        cancelled = isinstance(exc, asyncio.CancelledError)
        if tx is not None:
            try:
                log(c, tx, 'unknown', reason=str(exc)[:800], no_automatic_resume_or_replay=True)
            finally:
                if new_client is not None and brain.client is not new_client:
                    cleanup = asyncio.create_task(seal_preflight_worker(new_client, preflight_worker))
                    # Repeated cancellation cannot abandon the only owner of a
                    # late-spawning child. No recovery is resumed during cleanup.
                    while True:
                        try:
                            sealed = await asyncio.shield(cleanup)
                            break
                        except asyncio.CancelledError:
                            cancelled = True
                    c.stage_log(PREFIX+'cleanup_sealed', dict(transaction_id=tx.transaction_id,
                        transaction_still_unknown=True, **sealed))
        if cancelled:
            raise asyncio.CancelledError() from exc
        if not isinstance(exc, (Refused, OSError, ValueError, RuntimeError, KeyError)):
            raise
        runtime.emit('provider_reconstruction_refused', dict(reason=str(exc)[:800],
            failed_submission_id=failed_submission_id, allowance_reserved=tx is not None))
        return False


async def seal_preflight_worker(client, worker):
    """Join the retained startup worker, then close any actor it published late."""
    client.closed.set()  # Prohibits another startup attempt before either close.
    first_close_error = None
    try:
        await asyncio.to_thread(client.close)
    except Exception as exc:
        first_close_error = type(exc).__name__
    worker_error = None
    if worker is not None:
        try:
            await asyncio.shield(worker)
        except BaseException as exc:
            worker_error = type(exc).__name__
        if not worker.done():
            raise Refused('preflight worker still running; actor closure is not established')
    late_server = client.server
    await asyncio.to_thread(client.close)
    if late_server is not None and late_server.process.poll() is None:
        raise Refused('late preflight actor is still live')
    return dict(preflight_worker_terminal=worker is None or worker.done(),
        final_close_complete=True, late_process_pid=late_server.process.pid if late_server else None,
        late_process_returncode=late_server.process.poll() if late_server else None,
        first_close_error_type=first_close_error, preflight_terminal_error_type=worker_error,
        new_transport_not_installed=True)


def install(c, brain, tx, staged, conversation, body, seed_hash, history, receipt, selection, capacity):
    """Sole typed broken→fresh-seed transition; durable permission precedes mutation."""
    if (type(tx) is not Transition or tx.phase != 'new_transport_ready' or not c.broken
            or c.stage_submission != tx.old_submission or c.generation != tx.checkpoint['context_epoch']
            or c.runtime.closed or c.runtime.review.closed(tx.old_submission['request_id'])):
        raise Refused('typed reconstruction install preconditions changed')
    log(c, tx, 'committed', seed_hash=seed_hash, new_epoch=c.generation+1,
        old_submission_retired_not_executed=tx.old_submission)
    c.old_thread = tx.failed_delivery['thread_id']
    c.stage_submission = c.stage_response_call = None
    c.generation += 1
    c.stage_context_retention = copy.deepcopy(selection['context_retention'])
    c.stage_receipt = {**receipt, 'seed_hash': seed_hash}
    c.stage_seed = dict(body=body, hash=seed_hash, history=history)
    c.prepared_request = tx.old_submission['request_id']
    c.awaiting_delivery = c.requires_recovery = True
    c.broken = False
    c.discard_response = True
    c.delivered_revision = None
    for key in ('spatial_events', 'evidence', 'fetched_turn', 'prepared_delivery', 'recovery_notice'):
        setattr(c, key, getattr(staged, key))
    c.replies = []  # Preserved in prepared seed or the explicit dated pending-input projection.
    c.stage_notice = None
    c.stage_phase = 'provider_reconstruction_committed'
    c.stage_last_capacity = capacity
    c._provider_reconstruction = tx
    for plan in getattr(c.runtime, 'view_plans', {}).values():
        if plan['status'] == 'proposed':
            plan['status'] = 'context_reset'
            plan.pop('cap', None)
    brain.client = tx.new_client
    c.runtime.teacher_model_client = tx.new_client
    brain.conversation = conversation
    brain._input_history_tokens = 0


def on_submission(c, request_id, body):
    tx = getattr(c, '_provider_reconstruction', None)
    if tx is None:
        return
    if (tx.phase != 'committed' or request_id == tx.old_submission['submission_id']
            or c.runtime.closed or c.generation != tx.checkpoint['context_epoch']+1):
        raise Refused('not a new reconstruction provider submission')
    log(c, tx, 'submitted', new_submission_id=request_id,
        wire_sha256=hashlib.sha256(context_encoded(body)).hexdigest())
    tx.submission_id = request_id


def on_delivery(c, data):
    tx = getattr(c, '_provider_reconstruction', None)
    if tx is None:
        return
    d = public_turn_delivery(getattr(tx.new_client, '_turn_delivery', None))
    if (tx.phase != 'submitted' or not c.stage_submission or c.stage_submission['submission_id'] != tx.submission_id
            or not d or not d['local_result_delivered'] or not d['start_acknowledged']
            or not d['matching_terminal'] or not d['terminal_thread_matches'] or d['terminal_status'] != 'completed'
            or d['thread_id'] == tx.failed_delivery['thread_id'] or d['turn_id'] == tx.failed_delivery['turn_id']
            or (data.get('codex') or {}).get('thread_id') != d['thread_id'] or data.get('id') != d['turn_id']):
        raise Refused('matching successful NEW-process/thread/turn delivery required')
    process_identity(tx.new_client, c.runtime.cfg['review']['provider_reconstruction']['cli_sha256'])
    log(c, tx, 'confirmed', new_turn_delivery=d, unknown_old_usage_retained=True,
        normal_validation_and_kernel_admission_still_required=True)
    # A matching fresh-thread receipt is the typed transition that releases this
    # local discard latch. Ordinary schema/source/Kernel checks still follow.
    c.discard_response = False
    c._provider_reconstruction = None
