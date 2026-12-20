"""Regression coverage for the103 invalid-input chain and transport EOF."""
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from oeh_policy.context.action_executor import dispatch
from oeh_policy.context.action_recovery import correction_state
from oeh_policy.codex_teacher import CodexClient, AppServerChannelClosed
from oeh_policy.teacher import TeacherUnavailable
from test_task_tree_runtime import setup_brain, packet, envelope, mutation
from test_task_tree import split, goal


@pytest.mark.asyncio
async def test_current_alias_after_decompose_reaches_real_proposal(tmp_path):
    brain = setup_brain(tmp_path)
    reply = envelope(ops=mutation([split(goal('A', True), goal('B'))]),
                     binding={'node_id': 'current', 'revision': 1})
    brain._call = AsyncMock(return_value={'call_id': 'one', 'arguments': json.dumps(reply)})
    await brain._decide(None, packet(), [])
    assert brain._propose.await_count == 1
    attempt = brain.runtime.task_tree.state['attempts']['one']
    assert attempt['binding'] == {'node_id':'task-1','revision':1}
    assert brain.runtime.task_tree.current_id == 'task-1'


@pytest.mark.asyncio
async def test_failed_update_does_not_spend_last_auxiliary_round(tmp_path):
    brain = setup_brain(tmp_path)
    state = {'count': 3}
    bad = envelope(execute=False, ops=mutation([split(goal('A', True))], revision=999))
    with pytest.raises(ValueError, match='TaskTree update failed'):
        await dispatch(SimpleNamespace(), brain, bad, packet(), 'bad', state, 4)
    assert state['count'] == 3 and brain.runtime.task_tree.revision == 0
    good = envelope(execute=False, ops=mutation([split(goal('A', True))]))
    result = await dispatch(SimpleNamespace(), brain, good, packet(), 'good', state, 4)
    assert result['continue_turn'] and state['count'] == 4


@pytest.mark.asyncio
async def test_exhausted_auxiliary_round_rejects_before_working_set_mutation(tmp_path):
    brain = setup_brain(tmp_path)
    controller = SimpleNamespace(spatial_context=AsyncMock())
    value = envelope(execute=False)
    value['stmem_working_set'] = {'phase': 'x', 'entity_ids': [], 'reason': 'x'}
    with pytest.raises(ValueError, match='budget exhausted'):
        await dispatch(controller, brain, value, packet(), 'bad', {'count': 4}, 4)
    controller.spatial_context.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('binding', [{'node_id':'current','revision':0}, {'node_id':'task-0','revision':1}])
async def test_alias_does_not_repair_stale_revision_or_explicit_id(tmp_path, binding):
    brain = setup_brain(tmp_path)
    value = envelope(ops=mutation([split(goal('A', True))]), binding=binding)
    result = await dispatch(SimpleNamespace(), brain, value, packet(), 'bad', {'count':0}, 4)
    with pytest.raises(ValueError, match='binding'):
        brain.runtime.task_tree.check_binding(result['task_binding'])
    assert brain.runtime.task_tree.revision == 1  # update persists; no rollback claim


def test_same_time_correction_does_not_invent_evidence(tmp_path):
    brain = setup_brain(tmp_path)
    brain.runtime.task_tree.state['last_departure_time'] = 1.
    data = correction_state(brain.runtime, packet(), {'count':3}, 4)
    assert data['auxiliary_rounds_remaining'] == 1
    assert data['packet_sim_time_s'] == data['last_departure_time'] == 1.
    assert 'Never invent' in data['departure_hint']


def test_channel_closure_has_diagnostics_and_never_blindly_replays():
    client = CodexClient.__new__(CodexClient)
    client.cfg = {'max_attempts':4};client.closed = threading.Event();client.account = 0
    client._ensure = Mock();client._turn = Mock(side_effect=AppServerChannelClosed(-9))
    with pytest.raises(TeacherUnavailable) as error:
        client.create({'input':[]})
    assert client._turn.call_count == 1
    row = error.value.errors[0]
    assert row['returncode'] == -9 and row['delivery_state'] == 'unknown'
    assert not row['retry'] and not row['automatic_replay_safe']


def test_dead_process_without_eof_does_not_wait_forever(monkeypatch):
    from test_codex_unbounded_turn import stub
    client, calls, _ = stub(monkeypatch, [], advance_s=1)
    client.server.process = SimpleNamespace(poll=lambda: -9, returncode=-9)
    with pytest.raises(AppServerChannelClosed) as error:
        client._turn({'input':[], 'output_schema':{}})
    assert error.value.returncode == -9 and calls == ['turn/start']


def test_eof_without_exit_code_remains_unknown(monkeypatch):
    from test_codex_unbounded_turn import stub, message
    client, calls, _ = stub(monkeypatch, [message('__closed__')])
    client.server.process = SimpleNamespace(poll=lambda: None, returncode=None)
    with pytest.raises(AppServerChannelClosed) as error:
        client._turn({'input':[], 'output_schema':{}})
    assert error.value.returncode is None and calls == ['turn/start']
