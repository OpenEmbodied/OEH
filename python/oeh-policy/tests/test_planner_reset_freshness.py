"""Actual Teacher + staged reset delivery across a native observation update."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from oeh_policy import planner
from oeh_policy.teacher import TeacherBrain, TeacherFatal, TeacherUnavailable
from test_stage_reset_policy import setup, ready, control
from test_task_tree_runtime import seed_scene, envelope


async def committed(tmp_path, bounded=False):
    runtime, packet, client, _ = setup(tmp_path, bounded=bounded)
    runtime.cfg['mode'] = 'planner'
    runtime.gate = SimpleNamespace(step=0)
    runtime.planner_observation_sequence = 0
    runtime.planner_packet_stamp = planner.stamp(runtime)
    runtime.review.candidate = []
    packet['planner'] = {'owner': 'primary_llm', 'wam_status': 'not_queried'}
    runtime.memory.observe(packet, {})
    brain = TeacherBrain(runtime, client=client)
    controller, call_id = await ready(brain, packet)
    await controller.dispatch_actions(brain, control(packet), packet, call_id, {'count': 0}, 4)
    return runtime, packet, client, brain, controller


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('observation_when', ['before_seed', 'during_seed'])
async def test_changed_observation_delivers_immutable_seed_then_refreshes_without_dispatch(tmp_path, bounded, observation_when):
    runtime, packet, client, brain, c = await committed(tmp_path, bounded)
    pinned_seed = copy.deepcopy(c.stage_seed)
    before_tree = copy.deepcopy(runtime.task_tree.state)
    seed_answer = envelope(execute=True, query=[{'query_id': 'MUST_NOT_DISPATCH',
        'query': {'kind': 'task_tree_query', 'operation': 'subtree', 'node_id': 'task-0'}}])
    seed_answer['action'].update(mode='eef', candidate_id=None)
    client.responses = [{'codex': {'thread_id': 'new'}, 'output': [
        {'type': 'function_call', 'call_id': 'stale-seed-answer', 'name': 'robodojo_execute',
         'arguments': json.dumps(seed_answer)}]}, {'codex': {'thread_id': 'new'}}]
    # This is a native observation, not a Memory/packet rebinding. Rebinding is
    # delayed until delivery confirmation so the pinned seed stays immutable.
    def advance():
        runtime.gate.step = 1
        runtime.planner_observation_sequence = 1
    if observation_when == 'before_seed':
        advance()
    else:
        original_create = client.create
        def create(body):
            data = original_create(body)
            if len(client.bodies) == 3:advance()
            return data
        client.create = create
    calls = []
    async def wake(request_id, truncated, *, refresh_packet):
        assert c.stage_seed is None and c.thread_id == 'new'
        assert c.stage_records.read(kind='reset_confirmed')
        assert len(client.bodies) == 3
        calls.append('refresh_after_confirmation')
        refreshed = {**refresh_packet, 'native_step': 1, 'sim_time_s': 1.04,
                     'observation_id': runtime.observation_id}
        seed_scene(runtime, refreshed, count=3)
        refresh_packet.clear();refresh_packet.update(refreshed)
    runtime._review_wake = wake
    answer = await brain._call(packet)
    assert answer['call_id'] == 'call-4'
    assert len(client.bodies) == 4 and brain.tokens['input'] == 400
    assert calls == ['refresh_after_confirmation']
    assert client.bodies[2] == c.materialize(pinned_seed['body'])
    assert pinned_seed['hash'] in json.dumps(client.bodies[2])
    submitted = c.stage_records.read(kind='seed_submitted')
    assert len(submitted) == 1 and submitted[0]['epoch'] == 1
    assert submitted[0]['payload']['seed_hash'] == pinned_seed['hash']
    assert 'Read the refreshed observation' in json.dumps(client.bodies[3])
    assert packet['native_step'] == 1 and runtime.planner_packet_stamp == planner.stamp(runtime)
    assert c.stage_seed is None and not c.broken and not runtime.context_recovery_pending
    assert runtime.task_tree.state == before_tree
    runtime.stmem.query.assert_not_awaited()
    rejected = c.stage_records.read(kind='reset_response_not_executed')
    assert len(rejected) == 1 and rejected[0]['call_id'] == 'stale-seed-answer'
    assert rejected[0]['payload']['no_execution'] is True
    assert not any(r['call_id'] == 'stale-seed-answer' for r in c.stage_records.read(kind='operation_requested'))
    kinds = [r['kind'] for r in c.stage_records.rows]
    assert kinds.index('reset_committed') < kinds.index('seed_submitted') < kinds.index('reset_confirmed') < kinds.index('reset_response_not_executed')
    assert client.reset_context.call_count == 1


@pytest.mark.asyncio
async def test_unchanged_observation_does_not_add_provider_call(tmp_path):
    runtime, packet, client, brain, c = await committed(tmp_path)
    runtime._review_wake = AsyncMock()
    answer = await brain._call(packet)
    assert answer['call_id'] == 'call-3' and len(client.bodies) == 3
    runtime._review_wake.assert_not_awaited()
    assert not c.stage_records.read(kind='reset_response_not_executed')


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', [{}, {'thread_id': 'old'}, {'thread_id': 'new', 'native_items': [{'event': 'thread/compacted'}]}, 'transport'])
async def test_changed_observation_cannot_bypass_unknown_or_wrong_thread(tmp_path, bad):
    runtime, packet, client, brain, c = await committed(tmp_path)
    runtime.gate.step = 1;runtime.planner_observation_sequence = 1
    runtime._review_wake = AsyncMock()
    if bad == 'transport':
        original = client.create
        def fail(body):
            original(body)
            raise TeacherUnavailable('synthetic transport delivery unknown')
        client.create = fail
    else:client.responses = [{'codex': bad}]
    with pytest.raises((TeacherFatal, TeacherUnavailable)):
        await brain._call(packet)
    assert len(client.bodies) == 3 and c.broken and runtime.context_recovery_pending
    runtime._review_wake.assert_not_awaited()
    assert not c.stage_records.read(kind='reset_confirmed')
    assert not c.stage_records.read(kind='reset_response_not_executed')
