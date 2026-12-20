"""Staged reset uses actual Teacher calls and committed Memory, without a provider."""
import copy
import json
from unittest.mock import Mock

import pytest

from oeh_policy.teacher import TeacherBrain, TeacherFatal
from oeh_policy.context.config import reset_settings
from oeh_policy.context.interaction_records import InteractionRecords
from oeh_policy.context.reset_seed import action_evidence, current_plan
from test_task_tree_runtime import make_runtime, packet, seed_scene, ensure_tree, RecordingClient, envelope


def setup(tmp_path, *, bounded=False, budget=False):
    runtime = make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher'].update(max_attempts=1, context_policy={
        'policy': 'reset-policy', 'input_limit': 50000, 'soft_ratio': .01})
    p, _ = seed_scene(runtime, packet(), count=3)
    ensure_tree(runtime, p)
    client = RecordingClient([{'codex': {'thread_id': 'old'}},
        {'codex': {'thread_id': 'old'}, 'output': [{'type': 'function_call', 'name': 'robodojo_execute',
            'call_id': 'call-2', 'arguments': json.dumps(control(p))}]}, {'codex': {'thread_id': 'new'}}])
    client.reset_context = Mock()
    return runtime, p, client, TeacherBrain(runtime, client=client)


def control(p, epoch=0, **changes):
    result = envelope(execute=False)
    result['action'] = {'kind': 'context_control', 'operation': 'reset',
                        'request_id': p['request_id'], 'expected_epoch': epoch, 'reason': 'stage complete'}
    result.update(changes)
    return result


def test_provider_failure_codes_are_archived_without_messages_or_relaxing_recovery(tmp_path):
    from oeh_policy.teacher import TeacherUnavailable
    runtime, _, client, brain = setup(tmp_path)
    c = brain.context_controller
    c.stage_failure(TeacherUnavailable('private response text', [{
        'code': 'serverOverloaded', 'type': 'codex_turn_failed', 'attempt': 1, 'retry': False,
        'message': 'PRIVATE_DIAGNOSTIC_MUST_NOT_REENTER_CONTEXT', 'api_key': 'NEVER_COPY'}]))
    payload = c.stage_records.read(kind='delivery_unknown')[-1]['payload']
    assert payload['provider_errors'][0]['code'] == 'serverOverloaded'
    assert 'PRIVATE_DIAGNOSTIC' not in json.dumps(payload) and 'api_key' not in json.dumps(payload)
    assert payload['diagnostics_do_not_authorize_replay']
    assert c.broken and c.requires_recovery and runtime.context_recovery_pending
    assert client.bodies == []


async def ready(brain, p):
    c = brain.context_controller
    first = await brain._call(p)
    await c.dispatch_actions(brain, json.loads(first['arguments']), p, first['call_id'], {'count': 0}, 4)
    second = await brain._call(p)  # deliver ordinary reply and receive a control candidate
    return c, second['call_id']


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
async def test_staged_seed_and_confirmed_delivery_preserve_episode_accounting(tmp_path, bounded, budget):
    runtime, p, client, brain = setup(tmp_path, bounded=bounded, budget=budget)
    brain.conversation.add_error('OLD_CONVERSATION_MUST_NOT_REPLAY')
    c, cid = await ready(brain, p)
    assert c.stage_notice['delivered']
    assert sum(i.get('type') == 'image' for i in client.bodies[0]['input']) == 3
    query_state = {'count': 2}
    before = dict(brain.tokens)
    old = brain.conversation
    result = await c.dispatch_actions(brain, control(p), p, cid, query_state, 4)
    assert result['control_handled'] and result['continue_turn'] and result['attempt_id'] is None
    assert query_state == {'count': 2} and brain.tokens == before
    assert runtime.context_recovery_pending and c.awaiting_delivery
    assert brain.conversation is not old and c.generation == 1
    seed = json.dumps(brain.conversation.body())
    assert 'OLD_CONVERSATION_MUST_NOT_REPLAY' not in seed
    assert 'historical_interaction' in seed and 'TaskTree' in seed and 'execution_evidence' in seed
    assert c.stage_seed['hash'] in seed
    import hashlib
    from oeh_policy.context.interaction_records import encoded
    prepared = c.stage_records.read(kind='reset_prepared')[-1]['payload']
    digest = prepared.pop('seed_hash')
    assert hashlib.sha256(encoded(prepared)).hexdigest() == digest
    receipts = [json.loads(i['text'])['context_reset_receipt'] for i in brain.conversation.items
                if i.get('type') == 'text' and i['text'].startswith('{') and 'context_reset_receipt' in json.loads(i['text'])]
    assert receipts[0]['seed_hash'] == digest
    assert sum(i.get('type') == 'image' for i in brain.conversation.items) == 3
    await brain._call(p)
    assert not runtime.context_recovery_pending and not c.awaiting_delivery
    assert c.thread_id == 'new' and brain.tokens['input'] == 300 and brain.calls == 3
    assert client.reset_context.call_count == 1
    kinds = [r['kind'] for r in c.stage_records.rows]
    assert kinds.count('notice_prepared') == 1 and 'reset_confirmed' in kinds
    returned = c.stage_records.read(kind='operation_returned')
    assert any('result' in r['payload'] for r in returned)
    assert 'data:image' not in json.dumps(c.stage_records.read())


@pytest.mark.asyncio
@pytest.mark.parametrize('change', [
    {'stmem_working_set': {'phase': 'x', 'entity_ids': [], 'reason': 'x'}},
    {'semmem_update': {'update_id': 'bad'}}, {'task_binding': {}},
    {'memory_update': {}}, {'memory_query': [{'query_id': 'q', 'query': {}}]}, {'unexpected': 1}])
async def test_mixed_controls_rejected_before_any_write(tmp_path, change):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    before = copy.deepcopy(runtime.task_tree.state)
    rows = len(c.stage_records.rows)
    with pytest.raises(ValueError):
        await c.dispatch_actions(brain, control(p, **change), p, cid, {'count': 0}, 4)
    assert runtime.task_tree.state == before and len(c.stage_records.rows) == rows
    client.reset_context.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('condition', ['notice', 'epoch', 'request', 'call', 'pending', 'inflight', 'admitted', 'interrupted', 'images', 'capacity'])
async def test_invalid_or_incomplete_seed_never_switches(tmp_path, condition):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    value = control(p)
    if condition == 'notice': c.stage_notice['delivered'] = False
    if condition == 'epoch': value['action']['expected_epoch'] = True
    if condition == 'request': value['action']['request_id'] = 'stale'
    if condition == 'call': cid = 'not-delivered'
    if condition == 'pending': brain.conversation.add_error('unsent')
    if condition == 'inflight': runtime.executing = {'exec_id': 'x'}
    if condition in ('admitted', 'interrupted'):
        runtime.memory.action_history.record(condition, request_id='r', exec_id='x')
    if condition == 'images': seed_scene(runtime, p, empty=True)
    if condition == 'capacity': c.settings['hard_limit'] = 100
    before = copy.deepcopy(brain.conversation.body())
    with pytest.raises(ValueError):
        await c.dispatch_actions(brain, value, p, cid, {'count': 0}, 4)
    assert brain.conversation.body() == before
    client.reset_context.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', [{}, {'thread_id': 'old'}, {'thread_id': 'new', 'native_items': [{'event': 'thread/compacted'}]}, 'late', 'io'])
async def test_unconfirmed_delivery_retains_billed_usage_and_blocks_actions(tmp_path, bad):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    if isinstance(bad, dict): client.responses = [{'codex': bad}]
    if bad == 'late':
        original = client.create
        def late(body):
            data = original(body)
            runtime.review.closed = lambda _: True
            return data
        client.create = late
    if bad == 'io':
        original = c.stage_records.append
        def append(kind, *args, **kwargs):
            if kind == 'reset_confirmed': raise OSError('disk full')
            return original(kind, *args, **kwargs)
        c.stage_records.append = append
    with pytest.raises(TeacherFatal): await brain._call(p)
    assert brain.tokens['input'] == 300
    assert (tmp_path / 'teacher/call-0003-output.json').exists()
    assert runtime.context_recovery_pending and c.broken
    with pytest.raises(TeacherFatal): await brain._call(p)
    assert len(client.bodies) == 3


@pytest.mark.asyncio
async def test_archive_write_failure_prevents_memory_side_effect(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    call = await brain._call(p)
    c = brain.context_controller
    original = c.stage_records.append
    def fail(kind, *args, **kwargs):
        if kind == 'operation_requested': raise OSError('disk full')
        return original(kind, *args, **kwargs)
    c.stage_records.append = fail
    with pytest.raises(TeacherFatal):
        await c.dispatch_actions(brain, envelope(execute=False, query=[
            {'query_id': 'q', 'query': {'kind': 'memory_query', 'operation': 'snapshot'}}]), p, call['call_id'], {'count': 0}, 4)
    runtime.stmem.query.assert_not_awaited()
    assert c.broken


@pytest.mark.asyncio
async def test_query_archive_precedes_size_projection(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    runtime.stmem.query.return_value = {'status': 'ok', 'full': 'x' * 30000}
    call = await brain._call(p)
    c = brain.context_controller
    await c.dispatch_actions(brain, envelope(execute=False, query=[
        {'query_id': 'q', 'query': {'kind': 'memory_query', 'operation': 'snapshot'}}]), p, call['call_id'], {'count': 0}, 4)
    rows = [row for row in c.stage_records.read(kind='operation_returned') if 'result' in row['payload']]
    assert rows[-1]['payload']['result']['full'] == 'x' * 30000
    assert brain.memory_replies[-1][0]['memory_query_response']['result']['status'] == 'result_too_large'


def test_journal_isolation_hash_and_truncated_recovery(tmp_path):
    records = InteractionRecords(tmp_path, 'ep')
    value = {'a': [1]}
    records.append('test', value, epoch=0)
    value['a'].append(2)
    assert records.read()[0]['payload'] == {'a': [1]}
    (tmp_path / records.rows[0]['payload_ref']).write_text('{}')
    with pytest.raises(ValueError, match='checksum'): InteractionRecords(tmp_path, 'ep')
    records.path.write_bytes(b'{}')
    with pytest.raises(ValueError, match='incomplete'): InteractionRecords(tmp_path, 'ep')


@pytest.mark.parametrize('patch', [{'input_limit': True}, {'input_limit': 0}, {'soft_ratio': float('nan')},
    {'soft_ratio': 1}, {'reserve_tokens': 50000}, {'context_window': 1000}, {'extra': 1}])
def test_stage_config_rejects_ambiguous_capacity(patch):
    cfg = {'api': 'codex_app_server', 'max_attempts': 1,
           'context_policy': {'policy': 'reset-policy', 'input_limit': 50000, **patch}}
    with pytest.raises(ValueError): reset_settings(cfg)


def test_effective_limit_and_optional_contract():
    cfg = {'api': 'codex_app_server', 'max_attempts': 1, 'input_context': {'main_call_input_limit': 20000},
           'context_policy': {'policy': 'reset-policy', 'input_limit': 50000,
                              'context_window': 30000, 'output_reserve': 5000}}
    assert reset_settings(cfg)['hard_limit'] == 20000
    cfg['input_context']['enforce_budget'] = False
    assert reset_settings(cfg)['hard_limit'] == 25000
    from oeh_policy.llm_contract import interaction_contract, reset_contract
    assert 'context_control' not in interaction_contract(task_tree=True)
    assert 'context_control' in reset_contract(staged=True)


@pytest.mark.asyncio
async def test_action_history_pagination_and_identity(tmp_path):
    runtime = make_runtime(tmp_path)
    history = runtime.memory.action_history
    history.record('admitted', request_id='r', exec_id='a')
    for _ in range(130): history.record('operation', request_id='r')
    history.record('receipt', request_id='r', exec_id='b')
    assert (await action_evidence(runtime))['unresolved_admissions']
    history.record('receipt', request_id='r', exec_id='a')
    result = await action_evidence(runtime)
    assert not result['unresolved_admissions'] and result['cutoff'] == 132


def test_retired_plan_filter_keeps_event_and_source_immutable():
    state = {'nodes': {'a': {'kind': 'subgoal', 'children': ['b']}, 'b': {'kind': 'subgoal'},
                       'event': {'kind': 'event', 'event_type': 'failed_replan', 'removed_queue': ['a']}}}
    view = {'TaskTree': [[{'node_id': 'a'}, {'node_id': 'b'}, {'node_id': 'event'}]],
            'EventQueue': [{'node_id': 'event'}], 'current_node_id': 'new'}
    filtered = current_plan(view, state)
    assert filtered['TaskTree'] == [[{'node_id': 'event'}]]
    assert filtered['EventQueue'] == view['EventQueue'] and len(view['TaskTree'][0]) == 3


@pytest.mark.asyncio
async def test_real_decide_loop_routes_control_without_robot_attempt(tmp_path):
    from unittest.mock import AsyncMock
    from test_task_tree_runtime import mutation
    from test_task_tree import prepare
    runtime, p, client, brain = setup(tmp_path)
    first = envelope(execute=False, query=[{'query_id': 'q', 'query': {
        'kind': 'task_tree_query', 'operation': 'subtree', 'node_id': 'task-0'}}])
    last = envelope(ops=mutation([prepare()]), binding={'node_id': 'task-0', 'revision': 1})
    def answer(value, thread, cid):
        return {'codex': {'thread_id': thread}, 'output': [{'type': 'function_call',
            'name': 'robodojo_execute', 'call_id': cid, 'arguments': json.dumps(value)}]}
    client.responses = [answer(first, 'old', 'query'), answer(control(p), 'old', 'control'), answer(last, 'new', 'move')]
    async def propose(*args):
        brain.task_proposal_result = {'outcome': 'executed', 'executed_steps': 1}
        runtime.review.closed = lambda _: True
    brain._propose = AsyncMock(side_effect=propose)
    await brain._decide(None, p, [])
    assert brain.calls == 3 and brain.invalid == 0 and brain._propose.await_count == 1
    assert set(runtime.task_tree.state['attempts']) == {'move'}
    assert brain.context_controller.generation == 1


@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
def test_actual_thread_start_uses_staged_instructions_and_schema(tmp_path, bounded, budget):
    from types import SimpleNamespace
    from oeh_policy.codex_teacher import CodexClient
    from oeh_policy.llm_contract import reset_contract
    runtime = make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher'].update(max_attempts=1, context_policy={'policy': 'reset-policy', 'input_limit': 50000})
    client = CodexClient.__new__(CodexClient)
    client.prompt = 'warmup'; client.thread_id = None
    client.cfg = runtime.cfg['review']['teacher']; client.workdir = tmp_path
    requests = []
    def request(method, params, timeout):
        requests.append((method, params))
        return {'thread': {'id': str(len(requests)), 'path': 'fixture'}, 'model': 'fixture', 'reasoningEffort': 'low'}
    client.server = SimpleNamespace(request=request)
    brain = TeacherBrain(runtime, client=client)
    client._open_thread(); client.reset_context(); client._open_thread()
    assert all(reset_contract(staged=True) in params['baseInstructions'] for _, params in requests)
    assert any(s.get('properties', {}).get('kind', {}).get('enum') == ['context_control']
               for s in brain.conversation.body()['output_schema']['properties']['action']['anyOf'])


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['transport', 'source', 'unknown_operation'])
async def test_unknown_state_is_not_retried(tmp_path, failure):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    if failure == 'unknown_operation':
        with pytest.raises(TeacherFatal): c.stage_operation_record(p, cid, 'action', 'result_unknown', {})
    else:
        await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
        if failure == 'source': runtime.memory.observe({**p, 'instruction': 'new'}, {})
        if failure == 'transport': client.create = Mock(side_effect=RuntimeError('lost response'))
        with pytest.raises((TeacherFatal, RuntimeError)): await brain._call(p)
    assert c.broken and runtime.context_recovery_pending
    with pytest.raises(TeacherFatal): await brain._call(p)


@pytest.mark.asyncio
async def test_notice_once_and_reset_not_repeated_in_same_request(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    call = await brain._call(p)
    c.stage_notice = {'delivered': True}; c.stage_has_noncontrol = True
    with pytest.raises(ValueError, match='duplicate'):
        await c.dispatch_actions(brain, control(p, epoch=1), p, call['call_id'], {'count': 0}, 4)
    assert client.reset_context.call_count == 1


@pytest.mark.asyncio
async def test_recent_reply_images_retained_without_older_images(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    from oeh_policy.context.operation_records import run_aux
    from unittest.mock import AsyncMock
    call = await brain._call(p)
    c = brain.context_controller
    images = c._scene_images(c.fetched_turn)[0]
    c.stage_recent_call = call['call_id']; c.stage_has_noncontrol = True
    await run_aux(brain, p, call['call_id'], 'memory_query', AsyncMock(return_value={'_image_items': images[:1], 'status': 'ok'}))
    next_call = await brain._call(p)
    await c.dispatch_actions(brain, control(p), p, next_call['call_id'], {'count': 0}, 4)
    assert sum(i.get('type') == 'image' for i in brain.conversation.items) == 4


@pytest.mark.asyncio
async def test_unresolved_feedback_survives_until_matching_success(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    c.stage_operation_record(p, cid, 'semmem_update', 'exception', {'error_type': 'ValueError'})
    c.add_feedback(brain, {'error_type': 'recoverable_tool_input', 'error': 'stale revision', 'no_execution': True})
    c.stage_operation_record(p, cid, 'memory_query', 'returned', {'result': {'status': 'ok'}})
    assert c.stage_errors
    c.stage_operation_record(p, cid, 'semmem_update', 'returned', {'result': {'status': 'ok'}})
    assert not c.stage_errors


def test_invalid_configuration_fails_before_client_creation(tmp_path, monkeypatch):
    runtime = make_runtime(tmp_path, api='codex_app_server')
    runtime.cfg['review']['teacher'].update(context_policy={'policy': 'reset-policy', 'input_limit': 0})
    create = Mock()
    monkeypatch.setattr('oeh_policy.teacher.make_client', create)
    with pytest.raises(ValueError): TeacherBrain(runtime)
    create.assert_not_called()


@pytest.mark.asyncio
async def test_hard_capacity_stops_before_call_and_counts_complete_epoch(tmp_path):
    from oeh_policy.context.reset_capacity import estimate
    runtime, p, client, brain = setup(tmp_path)
    c = brain.context_controller
    brain.conversation.add_error('archived text ' * 200)
    await brain._call(p)
    before = estimate(c, brain, brain.conversation.items)['estimated_input']
    brain.conversation.add_error('pending text ' * 100)
    after = estimate(c, brain, brain.conversation.items)['estimated_input']
    assert after > before
    # Provider billed usage is not the size of the retained epoch.
    brain.conversation.last_input_tokens = 10**9
    assert estimate(c, brain, brain.conversation.items)['estimated_input'] == after
    c.settings['hard_limit'] = after - 1
    with pytest.raises(TeacherFatal, match='capacity'): await brain._call(p)
    assert brain.calls == 1 and len(client.bodies) == 1


@pytest.mark.asyncio
async def test_two_queries_do_not_resolve_each_others_errors(tmp_path):
    from oeh_policy.context.operation_records import run_aux
    from unittest.mock import AsyncMock
    runtime, p, client, brain = setup(tmp_path)
    c = brain.context_controller
    with pytest.raises(ValueError):
        await run_aux(brain, p, 'c1', 'memory_query', AsyncMock(side_effect=ValueError('bad node')), 'semmem', {'node_id': 'one'})
    await run_aux(brain, p, 'c2', 'memory_query', AsyncMock(return_value={'status': 'ok'}), 'semmem', {'node_id': 'two'})
    assert c.stage_errors
    await run_aux(brain, p, 'c3', 'memory_query', AsyncMock(return_value={'status': 'ok'}), 'semmem', {'node_id': 'one'})
    assert not c.stage_errors


@pytest.mark.asyncio
async def test_base_rejects_control_before_adjuncts(tmp_path):
    from unittest.mock import AsyncMock
    runtime = make_runtime(tmp_path)
    ensure_tree(runtime, packet())
    runtime.stmem.set_working_set = AsyncMock()
    brain = TeacherBrain(runtime, client=RecordingClient())
    value = control(packet(), stmem_working_set={'phase': 'bad', 'entity_ids': [], 'reason': 'bad'})
    with pytest.raises(ValueError, match='unavailable'):
        await brain.context_controller.dispatch_actions(brain, value, packet(), 'c', {'count': 0}, 4)
    runtime.stmem.set_working_set.assert_not_awaited()


@pytest.mark.asyncio
async def test_source_archive_corruption_blocks_reset(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    (tmp_path / 'teacher/call-0001-output.json').write_text('{}')
    with pytest.raises(TeacherFatal, match='checksum'):
        await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    client.reset_context.assert_not_called()
    assert c.broken and runtime.context_recovery_pending


@pytest.mark.asyncio
async def test_control_cannot_repeat_past_invalid_limit(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    client.responses = [{'codex': {'thread_id': 'old'}, 'output': [{'type': 'function_call',
        'name': 'robodojo_execute', 'call_id': f'bad-{i}', 'arguments': json.dumps(control(p, epoch=1))}]}
        for i in range(4)]
    with pytest.raises(RuntimeError, match='4 invalid'):
        await brain._decide(None, p, [])
    assert brain.invalid == 4 and not runtime.task_tree.state['attempts']
    client.reset_context.assert_not_called()


@pytest.mark.asyncio
async def test_cancelled_backend_rotation_never_reopens_old_execution(tmp_path):
    import asyncio
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    client.reset_context.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    assert c.broken and runtime.context_recovery_pending
    assert c.stage_phase == 'unknown'
    with pytest.raises(TeacherFatal):
        await brain._call(p)
    assert len(client.bodies) == 2


@pytest.mark.asyncio
async def test_receipt_journal_failure_after_confirmation_still_blocks_action(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    original = c.stage_records.append

    def fail_receipt(kind, *args, **kwargs):
        if kind == 'control_receipt_delivered':
            raise OSError('receipt journal unavailable')
        return original(kind, *args, **kwargs)

    c.stage_records.append = fail_receipt
    with pytest.raises(TeacherFatal):
        await brain._call(p)
    assert brain.tokens['input'] == 300
    assert c.broken and runtime.context_recovery_pending
    assert c.stage_seed is not None and c.awaiting_delivery
    with pytest.raises(ValueError, match='sole delivered model call'):
        await c.dispatch_actions(brain, envelope(), p, 'call-3', {'count': 0}, 4)


@pytest.mark.asyncio
async def test_planner_reset_freshness_guard_keeps_diagnostics_offline(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from oeh_policy import planner
    runtime, p, client, _ = setup(tmp_path)
    runtime.cfg['mode']='planner';runtime.gate=SimpleNamespace(step=1)
    runtime.planner_observation_sequence=1
    runtime.planner_packet_stamp=planner.stamp(runtime)
    brain=TeacherBrain(runtime,client=client)
    c,cid=await ready(brain,p)
    client.responses.append({'codex': {'thread_id': 'new'}})
    await c.dispatch_actions(brain,control(p),p,cid,{'count':0},4)
    original=client.create
    def create(body):
        result=original(body)
        if len(client.bodies)==3:
            runtime.planner_observation_sequence+=1
        return result
    client.create=create
    async def refreshed(runtime,packet):
        runtime.planner_packet_stamp=planner.stamp(runtime)
        return False
    monkeypatch.setattr(planner,'refresh',refreshed)
    await brain._call(p)
    assert len(client.bodies)==4 and client.reset_context.call_count==1
    record=c.stage_records.read(kind='reset_response_not_executed')[-1]['payload']
    assert record['guard_diagnostics']['stale_before_submission'] is False
    assert record['guard_diagnostics']['at_delivery']['observed_stamp']==[1,2]
    assert 'guard_diagnostics' not in json.dumps(client.bodies)
    assert 'planner_observation_at_submission' in json.loads((brain.directory/'call-0003.json').read_text())
