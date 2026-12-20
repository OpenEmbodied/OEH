"""Post-motion ownership, lossless references and no-extra-call reset boundaries."""
import copy
import json
from types import SimpleNamespace

import pytest

from oeh_policy import planner
from oeh_policy.context import after_action
from oeh_policy.context.state_refs import state_text
from oeh_policy.context.retained_context import recent_interaction
from oeh_policy.review import intent_from_decision, validate_teacher_response
from oeh_policy.teacher import TeacherBrain
from oeh_policy.memory.task_tree_runtime import source, ensure_tree
from test_planner_mode import setup, query, action, envelope
from test_task_tree_runtime import RecordingClient, mutation
from test_task_tree import prepare


def post_query(packet):
    return {k: v for k, v in query(packet).items() if k != 'request_id'}


def advance(runtime, packet):
    runtime.gate.step += 1
    runtime.planner_observation_sequence += 1
    planner.begin_observation(runtime)
    new = {**packet, 'request_id': 'next', 'decision': 1,
           'native_step': runtime.gate.step, 'sim_time_s': .04,
           'observation_id': runtime.review.observation_id,
           'candidate_id': runtime.review.candidate_id}
    runtime.review.packet = new
    runtime.memory.observe(new, runtime.observation)
    return new


@pytest.mark.asyncio
@pytest.mark.parametrize('count', [None, 0, 1])
async def test_post_query_requires_full_receipt_then_uses_new_observation_once(
        tmp_path, config, observation, backend, count):
    runtime, packet = setup(tmp_path, config, observation, backend)
    brain = TeacherBrain(runtime, client=RecordingClient())
    request = envelope(action(packet)); request['after_action'] = [post_query(packet)]
    after_action.validate(brain.context_controller, request)
    brain.task_proposal_result = {'outcome': 'executed', 'result': {'executed_steps': count}}
    runtime.previous_receipt = {'executed_steps': 1}  # A later hold cannot stand in for this proposal.
    after_action.arm(brain, request['after_action'], packet, 'c1', None, {'steps': 1})
    assert backend.calls == 0
    new = advance(runtime, packet)
    runtime.observation['instruction'] = 'POST ACTION OBSERVATION'
    await after_action.consume(brain, new)
    await after_action.consume(brain, new)
    assert brain.calls == 0
    assert backend.calls == int(count == 1)
    if count == 1:
        assert backend.updates[-1]['instruction'].startswith('POST ACTION OBSERVATION')
        result = brain.context_controller.replies[-1][0]['wam_query_response']
        assert result['status'] == 'proposed' and result['native_step'] == 1
        assert result['observation_id'] == new['observation_id']
        planner.check_candidate(runtime, result['candidate_id'], None)


@pytest.mark.asyncio
async def test_post_query_never_rebinds_changed_tree(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend, tree=True)
    ensure_tree(runtime, packet)
    runtime.task_tree.update(mutation([prepare()]), source=source(packet, 'prepare'))
    binding = {'node_id': runtime.task_tree.current_id, 'revision': runtime.task_tree.revision}
    brain = TeacherBrain(runtime, client=RecordingClient())
    brain.task_proposal_result = {'outcome': 'executed', 'result': {'executed_steps': 1}}
    runtime.previous_receipt = {'executed_steps': 1}
    after_action.arm(brain, [post_query(packet)], packet, 'c1', binding, {'steps': 1})
    update = mutation([prepare()]); update.update(update_id='new', expected_revision=1)
    runtime.task_tree.update(update, source=source(packet, 'new'))
    await after_action.consume(brain, advance(runtime, packet))
    assert backend.calls == 0
    assert brain.context_controller.replies[-1][0]['wam_query_response']['status'] == 'not_queried'


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', ['duplicate', 'query_main', 'bad_time', 'reset_first'])
async def test_invalid_post_operations_precede_all_mutations(tmp_path, config, observation, backend, bad):
    runtime, packet = setup(tmp_path, config, observation, backend)
    brain = TeacherBrain(runtime, client=RecordingClient())
    c = brain.context_controller
    c.staged = True; c.generation = 0; c.stage_notice = {'delivered': True}
    reset = {'kind': 'context_control', 'operation': 'reset', 'expected_epoch': 0,
             'reason': 'boundary', 'execution_history_start_time_s': None}
    request = envelope(action(packet)); request['after_action'] = [post_query(packet)]
    if bad == 'duplicate': request['after_action'] *= 2
    if bad == 'query_main': request['action'] = query(packet)
    if bad == 'bad_time': request['after_action'] = [{**reset, 'execution_history_start_time_s': float('nan')}]
    if bad == 'reset_first': request['after_action'] = [reset, post_query(packet)]
    from oeh_policy.context.action_executor import dispatch
    with pytest.raises(ValueError):
        await dispatch(c, brain, request, packet, 'c1', {'count': 0}, 4)
    assert backend.calls == 0


@pytest.mark.asyncio
async def test_same_reply_executes_multiple_auxiliary_queries_and_atomic_operations(
        tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend, tree=True)
    ensure_tree(runtime, packet)
    brain = TeacherBrain(runtime, client=RecordingClient())
    # Two operations in one atomic update, two queries of the committed result.
    request = envelope(None, update=mutation([prepare(), prepare()]))
    request['memory_query'] = [{'query_id': str(i), 'query': {
        'kind': 'task_tree_query', 'operation': 'subtree', 'node_id': 'task-0'}} for i in range(2)]
    result = await brain.context_controller.dispatch_actions(brain, request, packet, 'c1', {'count': 0}, 4)
    assert result['continue_turn'] and runtime.task_tree.revision == 1
    replies = [x[0] for x in brain.context_controller.replies]
    assert len([x for x in replies if 'memory_query_response' in x]) == 2
    assert brain.calls == 0 and backend.calls == 0


def test_same_observation_refs_preserve_values_changes_and_new_thread():
    c = SimpleNamespace()
    raw = {'state_context': {'framework_context': {'observation_id': 'o1',
        'finish_budget': {'assumptions': ['precise assumption ' * 20], 'slack': 10}},
        'machine_state': {'position': list(range(100))}, 'response_timing': {'remaining': 10}}}
    before = copy.deepcopy(raw)
    one = json.loads(state_text(c, json.dumps(raw)))
    two = json.loads(state_text(c, json.dumps(raw)))
    assert 'context_state_id' in one['state_context'] and 'context_state_id' not in two['state_context']
    assert len(json.dumps(two)) < len(json.dumps(raw))
    restored = recent_interaction({'records': [{'kind': 'operation_returned', 'payload': two}]},
                                 state_definitions=c._context_state_definitions)
    assert restored['records'][0]['payload'] == raw
    raw['state_context']['framework_context']['finish_budget']['slack'] = 9
    changed = json.loads(state_text(c, json.dumps(raw)))
    assert changed['state_context']['framework_context']['finish_budget']['slack'] == 9
    assert 'context_state_ref' in changed['state_context']['machine_state']
    raw['state_context']['framework_context']['observation_id'] = 'o2'
    assert 'context_state_ref' not in state_text(c, json.dumps(raw))
    assert 'context_state_ref' not in state_text(SimpleNamespace(), json.dumps(before))


@pytest.mark.asyncio
@pytest.mark.parametrize('uncovered', [False, True])
async def test_piggyback_reset_preserves_queued_evidence_without_delivery_only_call(tmp_path, uncovered):
    from test_stage_reset_policy import setup as reset_setup, ready, control
    runtime, packet, client, brain = reset_setup(tmp_path)
    c, cid = await ready(brain, packet)
    await c.add_observation(brain, packet, [])
    c.replies.append(({'post_query_evidence': {'status': 'ok', 'value': 'MUST_SURVIVE'}}, []))
    if uncovered:
        brain.conversation.add_error('UNDELIVERED FEEDBACK MUST NOT DISAPPEAR')
        old = brain.conversation
        with pytest.raises(ValueError, match='undelivered input'):
            await c.stage_control(brain, control(packet), packet, cid, carry_replies=True)
        assert brain.conversation is old and c.replies
        client.reset_context.assert_not_called()
    else:
        await c.stage_control(brain, control(packet), packet, cid, carry_replies=True)
        assert len(client.bodies) == 2  # no extra control or reply-only model turn
        assert 'MUST_SURVIVE' in json.dumps(brain.conversation.body())
        assert not c.replies and c.awaiting_delivery
        await brain._call(packet)
        assert len(client.bodies) == 3 and c.thread_id == 'new'
        assert not runtime.context_recovery_pending


@pytest.mark.parametrize('steps', [1, 3])
def test_eef_budget_reuses_tracker_without_extending_motion(tmp_path, config, observation, backend, steps):
    runtime, packet = setup(tmp_path, config, observation, backend)
    choice = action(packet)
    choice['target']['left']['position'][0] += .045
    choice['steps'] = steps
    decision = validate_teacher_response(choice, packet, runtime.method.limits, planner=True)
    params = intent_from_decision(decision, packet['observation_id'], packet['candidate_id'])
    rows = runtime.method.rows(params, [], runtime.observation['state'])
    before = copy.deepcopy(rows)
    report = runtime.method.eef_command_budget(params, runtime.observation['state'])
    assert report['command_steps_to_target'] == 3
    assert report['requested_prefix_reaches_target'] == (steps == 3)
    assert len(rows) == steps and str(rows) == str(before)
    assert backend.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('with_query', [False, True])
async def test_teacher_consumes_post_reset_before_next_submission(tmp_path, monkeypatch, with_query):
    from test_stage_reset_policy import setup as reset_setup, ready
    runtime, packet, client, _ = reset_setup(tmp_path)
    runtime.cfg['mode'] = 'planner'
    runtime.gate = SimpleNamespace(step=1)
    runtime.planner_packet_stamp = planner.stamp(runtime)
    brain = TeacherBrain(runtime, client=client)
    c, cid = await ready(brain, packet)
    operations = [{'kind': 'context_control', 'operation': 'reset', 'expected_epoch': 0,
                   'execution_history_start_time_s': None, 'reason': 'after completed motion'}]
    if with_query:
        operations.insert(0, post_query(packet))
        async def queried(*args):
            return {'status': 'proposed', 'executed_steps': 0, 'candidate_id': 'POST_WAM'}
        monkeypatch.setattr(planner, 'query_wam', queried)
    brain._after_action_pending = {'operations': operations, 'binding': None,
        'source_request_id': 'completed-earlier-request', 'source_call_id': cid}
    await c.add_observation(brain, packet, [])
    await brain._call(packet)
    assert len(client.bodies) == 3 and brain.calls == 3
    assert c.generation == 1 and c.thread_id == 'new' and c.stage_seed is None
    assert client.reset_context.call_count == 1 and brain._after_action_pending is None
    if with_query:
        assert 'POST_WAM' in json.dumps(client.bodies[-1])
