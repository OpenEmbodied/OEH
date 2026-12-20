"""Mechanism-only descriptions and Context-owned action/response integration."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from oeh_policy.context.action_contract import runtime_tool, policy_prompt
from oeh_policy.context.action_executor import dispatch
from oeh_policy.llm_contract import interaction_contract
from oeh_policy.memory.module_desc import ModuleDesc
from oeh_policy.review import tool_spec


@pytest.mark.parametrize('policy', [None, 'base-policy', 'hierarchical-policy'])
def test_context_assembles_only_enabled_actions_and_keeps_original_schema(policy):
    runtime = SimpleNamespace(cfg={'mode': 'review-stmem', 'review': {}},
                              method=SimpleNamespace(arms=('left', 'right'), gripper=True))
    if policy:
        runtime.cfg['semmem'] = {'policy': policy}
    tool = runtime_tool(runtime)
    fields = tool['parameters']['properties']
    assert set(fields) == {'action', 'stmem_working_set', 'memory_update', 'memory_query'} | (
        {'semmem_update', 'task_binding'} if policy == 'hierarchical-policy' else set())
    assert fields['action']['anyOf'][0]['properties'].keys() == tool_spec()['parameters']['properties'].keys()
    assert policy_prompt(policy or 'stmem') == interaction_contract(task_tree=policy == 'hierarchical-policy')


def test_module_description_is_purpose_and_ownership_not_interactive_action_list():
    desc = ModuleDesc()
    for tree in (False, True):
        text = desc.get(task_tree=tree)
        assert 'STMem stores spatial evidence' in text
        assert 'ContextController assembles enabled action schemas' in text
        assert 'memory_update={' not in text and 'operation:"prepare"' not in text
        assert 'In review-stmem return' not in text and 'task_binding=' not in text
        # Mechanism regions can be separated by Context-owned action rules.
        assert all(part in interaction_contract(task_tree=tree) for part in text.split('\n\n'))
    assert desc.read_snapshot()['snapshot'] == desc.get(task_tree=True)
    semantic = desc.get(task_tree=True)
    assert 'the first unfinished smallest subgoal must have a directly assessable achievement condition' in semantic
    assert 'This timeline is a helper after context compression or reset' in semantic
    assert 'Past observations retain their original evidence times' in semantic
    assert 'first unfinished smallest subgoal' not in desc.get(task_tree=False)


def setup_dispatch(writer):
    runtime = SimpleNamespace(stmem=SimpleNamespace(set_working_set=writer), cfg={}, emit=lambda *args: None)
    brain = SimpleNamespace(runtime=runtime, memory_replies=[], working_set={'phase': 'old'})
    controller = SimpleNamespace(spatial_context=AsyncMock(return_value={'entities': []}))
    packet = {'request_id': 'r', 'observation_id': 'o', 'sim_time_s': 1.}
    envelope = {'action': {'mode': 'hold'}, 'stmem_working_set': {'phase': 'new', 'entity_ids': [], 'reason': 'look'},
                'memory_update': None, 'memory_query': []}
    return controller, brain, packet, envelope


@pytest.mark.asyncio
async def test_working_set_response_is_queued_and_primary_action_preserved():
    writer = AsyncMock(return_value={'status': 'stored'})
    controller, brain, packet, envelope = setup_dispatch(writer)
    output = await dispatch(controller, brain, envelope, packet, 'c', {'count': 0}, 4)
    assert output['action'] == envelope['action'] and not output['continue_turn']
    assert brain.memory_replies == [({'stmem_working_set_response': {'status': 'stored'}}, [])]
    assert brain.working_set == envelope['stmem_working_set']
    writer.assert_awaited_once()


@pytest.mark.asyncio
async def test_working_set_failure_never_queues_success_or_changes_selection():
    controller, brain, packet, envelope = setup_dispatch(AsyncMock(side_effect=OSError('disk failed')))
    with pytest.raises(ValueError, match="dependent action not executed"):
        await dispatch(controller, brain, envelope, packet, 'c', {'count': 0}, 4)
    assert brain.working_set == {'phase': 'old'}
    assert brain.memory_replies[0][0]['stmem_working_set_response']['status'] == 'update_failed'


@pytest.mark.asyncio
async def test_rejected_empty_response_does_not_consume_auxiliary_round():
    controller, brain, packet, envelope = setup_dispatch(AsyncMock())
    envelope.update(action=None, stmem_working_set=None)
    count = {'count': 0}
    for _ in range(2):
        with pytest.raises(ValueError, match='requires at least one'):
            await dispatch(controller, brain, envelope, packet, 'c', count, 4)
    assert count['count'] == 0


@pytest.mark.asyncio
async def test_working_set_failure_reaches_next_actual_request_without_primary_execution(tmp_path):
    import json
    from oeh_policy.teacher import TeacherBrain
    from test_task_tree_runtime import make_runtime, packet, action, envelope, RecordingClient, text_packages
    runtime = make_runtime(tmp_path)
    runtime.cfg.pop('semmem')
    runtime.stmem.set_working_set = AsyncMock(side_effect=OSError('disk failed'))
    first = envelope()
    first['stmem_working_set'] = {'phase': 'uncommitted', 'entity_ids': [], 'reason': 'look'}
    second = envelope()
    def answer(value):
        return {'output': [{'type': 'function_call', 'name': 'robodojo_execute',
                            'call_id': 'call', 'arguments': json.dumps(value)}]}
    client = RecordingClient([answer(first), answer(second)])
    brain = TeacherBrain(runtime, client=client)
    async def propose(*args):
        assert len(client.bodies) == 2
        runtime.review.closed = lambda _: True
    brain._propose = AsyncMock(side_effect=propose)
    await brain._decide(None, packet(), [])
    assert brain._propose.await_count == 1 and runtime.stmem.set_working_set.await_count == 1
    assert brain.working_set['phase'] == 'unknown'
    responses = [p['stmem_working_set_response'] for p in text_packages(client.bodies[1])
                 if 'stmem_working_set_response' in p]
    assert responses == [{'status': 'update_failed', 'error_type': 'OSError', 'commit_status': 'unknown'}]


@pytest.mark.asyncio
async def test_working_set_cancellation_is_not_converted_to_recoverable_error():
    import asyncio
    controller, brain, packet, envelope = setup_dispatch(AsyncMock(side_effect=asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        await dispatch(controller, brain, envelope, packet, 'c', {'count': 0}, 4)
    assert brain.memory_replies == []
    assert brain.working_set == {'phase': 'old'}
