"""Policy separation, safe leaf departures, information conservation and actual model delivery."""
import copy
import json

import pytest
from jsonschema import validate

from oeh_policy.state_context import model_context as state_context
from oeh_policy.task_tree import validate_config
from oeh_policy.task_tree_runtime import update_schema, query_schema, ensure_tree, source
from oeh_policy.teacher import TeacherBrain, runtime_tool
from test_task_tree import tree, update, goal, split, prepare, complete, replan, SOURCE
from test_task_tree_runtime import make_runtime, packet, RecordingClient, text_packages


def depart(t, op, timestamp, **extra):
    value = {'update_id': 'u' + str(t.revision), 'expected_revision': t.revision, 'operations': [op]}
    return t.update(value, source={**SOURCE, 'sim_time_s': timestamp, 'evidence_time': timestamp, **extra})


def test_optional_single_evidence_and_strict_global_departure_clock(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('A', True), goal('B', True)))
    first = t.current_id
    op = complete(); op['evidence_refs'] = []
    validate({'update_id': 'finish', 'expected_revision': 1, 'operations': [op]}, update_schema())
    depart(t, op, 10.)
    assert t.state['nodes'][first]['departure']['evidence_provided_at'] == 10.
    assert t.state['nodes'][first]['departure']['evidence_valid'] is False
    before = t.path.read_bytes()
    for timestamp in [9., 10., float('nan')]:
        with pytest.raises(ValueError): depart(t, op, timestamp)
        assert t.path.read_bytes() == before
    depart(t, op, 11.)
    assert t.current_id is None
    root = t.state['nodes']['task-0']
    assert root['completion']['evidence'] == {'kind': 'all_required_children_achieved', 'last_leaf_time': 11.}
    assert 'departure' not in root  # Structural parent evidence adds no independent timed claim.


def test_unknown_or_multiple_citations_rejected_but_no_citation_allowed(tmp_path):
    t = tree(tmp_path)
    update(t, prepare())
    for refs in [['unpublished'], ['a', 'b']]:
        op = {**complete(), 'evidence_refs': refs}
        with pytest.raises(ValueError): depart(t, op, 1., available_evidence_refs=['a'])
    assert t.state['last_departure_time'] is None
    depart(t, {**complete(), 'evidence_refs': []}, 1., available_evidence_refs=[])
    assert t.current_id is None


def test_replan_retains_failed_subgoal_consumes_leaf_slot_and_is_current_only(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('A', True), goal('B', True)))
    original = t.current_id
    op = replan(1, [goal('C', True)])
    before = copy.deepcopy(t.state)
    with pytest.raises(ValueError, match='current'):
        depart(t, {**op, 'node_id': 'task-2'}, 2.)
    assert t.state == before
    depart(t, op, 2.)
    rp = next(n for n in t.state['nodes'].values() if n.get('event_type') == 'failed_replan')
    assert rp['subgoal'] == 'A' and rp['status'] == 'failed_replan'
    assert rp['failed_node_id'] == original and rp['child_count'] == 0
    assert t.state['nodes'][original]['departure']['outcome'] == 'failed_replan'
    with pytest.raises(ValueError, match='time conflict'):
        depart(t, {**complete(), 'evidence_refs': []}, 2.)
    depart(t, {**complete(), 'evidence_refs': []}, 3.)
    assert rp['node_id'] in t.state['nodes']['task-0']['completion']['failed_replan_ids']
    assert t.state['nodes']['task-0']['child_count'] == 4


@pytest.mark.xfail(strict=True, reason="Inherited defect, awaiting decision (frozen commits fail the same way): a leaf split in the same response can complete on its old parent's evidence")
def test_old_parent_evidence_cannot_complete_newly_created_leaf_in_same_response(tmp_path):
    t = tree(tmp_path)
    before = t.path.read_bytes()
    value = {'update_id': 'bad', 'expected_revision': 0,
             'operations': [split(goal('child', True)), {**complete(), 'evidence_refs': []}]}
    with pytest.raises(ValueError, match='previous leaf'):
        t.update(value, source=SOURCE)
    assert t.path.read_bytes() == before


def test_full_tree_queues_and_current_queue_share_node_shape_and_parent_counts(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('A'), goal('B')), split(goal('a', True)))
    full = t.query('full_tree')['TaskTree']
    queues = t.query('all_queues')['TaskQueues']
    assert full[0] == queues[0]
    assert t.query('queue')['TaskQueue'] == queues[-1]
    flat = {node['node_id']: node for row in full for node in row}
    assert len(full) == 3 and full[1][0]['subgoal'] == 'A'
    for row in full:
        for node in row:
            assert node['child_count'] == len(node['children'])
            assert node['parent_id'] is None or node['parent_id'] in flat
    for operation in ['full_tree', 'all_queues', 'queue']:
        validate({'kind': 'task_tree_query', 'operation': operation, 'node_id': None}, query_schema())
    with pytest.raises(ValueError): t.query('full_tree', 'historical-guess')


def test_full_recovery_keeps_action_results_from_completed_leaves(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('A', True), goal('B', True)))
    binding = {'node_id': t.current_id, 'revision': t.revision}
    t.record_attempt('past-action', binding, source=SOURCE, action={'mode': 'student'})
    t.record_result('past-action', {'executed_steps': 1})
    depart(t, {**complete(), 'evidence_refs': []}, 1.)
    assert 'action_attempts' not in t.context()
    for restored in [t.context(full=True), t.query('full_tree')]:
        assert 'action_attempts' not in restored
    assert t.state['attempts']['past-action']['result'] == {'executed_steps': 1}


@pytest.mark.asyncio
@pytest.mark.parametrize('policy', ['base-policy', 'hierarchical-policy'])
@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('budget', [False, True])
async def test_policies_deliver_same_complete_base_context_with_different_tools(tmp_path, policy, bounded, budget):
    runtime = make_runtime(tmp_path, bounded=bounded, budget=budget)
    runtime.cfg['semmem'] = {'policy': policy}
    runtime.cfg['action_limits'] = {'frame': 'env_relative_world', 'left_xyz_bounds': [[-1, 1]] * 3}
    p = packet()
    p.update(current_eef={'left': {'position': [1, 2, 3]}}, episode_start_eef={'left': {'position': [0, 0, 0]}},
             previous_result={'executed_steps': 1}, task_spec={'source_pin': 'public-source', 'role_assumption': 'unverified'},
             task_started=True, remaining_steps=20, custom_framework_field={'keep': 'all prior fields'})
    runtime.observation = {'state': {'left_ee_pose': [1, 2, 3, 1, 0, 0, 0], 'native_success': 'SECRET'}}
    ensure_tree(runtime, p)
    runtime.memory.observe(p, runtime.observation)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain._call(p)
    context = [part['semantic_context'] for part in text_packages(client.bodies[-1]) if 'semantic_context' in part][-1]
    assert context['policy'] == policy
    semantic = context
    context = [part['state_context'] for part in text_packages(client.bodies[-1]) if 'state_context' in part][-1]
    assert not {'framework_context', 'machine_state', 'constraints'} & semantic.keys()
    assert context['framework_context']['custom_framework_field'] == {'keep': 'all prior fields'}
    if bounded:
        from oeh_policy.input_context import packet as project_packet
        assert context['framework_context']['student_proposal'] == project_packet(p, 3)['student_proposal']
    else:
        assert context['framework_context']['student_proposal'] == p['student_proposal']
    assert context['framework_context']['instruction'] == p['instruction']
    assert context['framework_context']['task_spec']['source_pin'] == 'public-source'
    assert 'task_spec' not in context['constraints'] and 'task_spec' not in context
    assert context['constraints']['unresolved_assumptions'] == 'unverified'
    assert context['constraints']['action_limits'] == runtime.cfg['action_limits']
    assert context['constraints']['preconditions'] is None
    assert 'native_success' not in context['machine_state']
    assert context['machine_state']['left_ee_pose'] == [1, 2, 3, 1, 0, 0, 0]
    props = runtime_tool(runtime)['parameters']['properties']
    assert ('semmem_update' in props) == (policy == 'hierarchical-policy')
    assert ('partial_tree' in semantic) == (policy == 'hierarchical-policy')
    assert 'TaskTree' not in semantic and 'TaskQueues' not in semantic
    assert (getattr(runtime, 'task_tree', None) is None) == (policy == 'base-policy')


@pytest.mark.asyncio
async def test_partial_is_only_delivered_on_update_and_full_only_after_recovery(tmp_path):
    runtime = make_runtime(tmp_path)
    t = ensure_tree(runtime, packet())
    client = RecordingClient(); brain = TeacherBrain(runtime, client=client)
    async def latest():
        await brain._call(packet())
        return [p['semantic_context'] for p in text_packages(client.bodies[-1]) if 'semantic_context' in p][-1]
    initial = await latest()
    assert 'partial_tree' in initial and 'TaskTree' not in initial
    unchanged = await latest()
    assert 'partial_tree' not in unchanged and unchanged['current_task'] == initial['current_task']
    update(t, prepare())
    changed = await latest()
    assert 'partial_tree' in changed
    t.record_attempt('a', {'node_id': t.current_id, 'revision': t.revision}, source=SOURCE, action={'mode': 'student'})
    no_tree_update = await latest()
    assert 'partial_tree' not in no_tree_update and 'action_attempts' not in no_tree_update
    brain.task_tree_requires_recovery = True
    recovered = await latest()
    assert recovered['TaskTree'] == t.model_tree_rows() and recovered['TaskQueues'] == t.model_queue_rows()
    assert 'action_attempts' not in recovered
    assert 'a' in t.state['attempts']


@pytest.mark.parametrize('policy', ['base-policy', 'hierarchical-policy'])
@pytest.mark.parametrize('bounded', [False, True])
def test_base_keeps_existing_numeric_candidate_and_result_projection(tmp_path, policy, bounded):
    runtime = make_runtime(tmp_path, bounded=bounded)
    runtime.cfg['semmem'] = {'policy': policy}
    p = packet()
    p.update(student_proposal={'table': [[i, .123456789] for i in range(5)], 'rows': 5},
             previous_result={'executed_steps': 2, 'assessment': {'position': .987654321}, 'debug_trace': 'raw audit'},
             counters={'executed': 2}, task_spec={'id': 'public', 'protocol': 'original task rules'})
    original = copy.deepcopy(p)
    result = state_context(runtime, p)
    framework = result['framework_context']
    if bounded:
        from oeh_policy.input_context import packet as project_packet
        expected = project_packet(p, 3)
        assert framework['student_proposal'] == expected['student_proposal']
        assert framework['previous_result'] == expected['previous_result']
    else:
        assert framework['student_proposal'] == p['student_proposal']
        assert framework['previous_result'] == p['previous_result']
    assert framework['counters'] == p['counters']
    assert framework['task_spec'] == p['task_spec']
    assert 'task_spec' not in result['constraints']
    assert p == original  # Execution/archive precision is never changed.


@pytest.mark.asyncio
async def test_actual_normal_input_excludes_audit_but_queries_and_recovery_keep_it(tmp_path):
    runtime = make_runtime(tmp_path)
    t = ensure_tree(runtime, packet())
    audit = 'PRIVATE_ACTION_AUDIT_' * 2000
    t.update({'update_id': 'split', 'expected_revision': 0,
              'operations': [split(goal('A', True), goal('B', True))]}, source={**SOURCE, 'audit': audit})
    t.record_attempt('attempt', {'node_id': t.current_id, 'revision': t.revision},
                     source=SOURCE, action={'mode': 'student', 'detail': audit})
    client = RecordingClient(); brain = TeacherBrain(runtime, client=client)
    await brain._call(packet())
    normal = [p['semantic_context'] for p in text_packages(client.bodies[-1]) if 'semantic_context' in p][-1]
    assert audit not in json.dumps(normal) and 'action_attempts' not in normal
    assert normal['current_task']['achievement_condition'] == 'visible result'
    assert normal['current_task']['required_evidence'] == ['current vision']
    assert normal['current_task']['parent_id'] == 'task-0'
    assert audit not in json.dumps(t.query('subtree', t.current_id))
    assert audit not in json.dumps(t.query('full_tree'))
    assert audit in json.dumps(t.state)
    brain.task_tree_requires_recovery = True
    await brain._call(packet())
    restored = [p['semantic_context'] for p in text_packages(client.bodies[-1]) if 'semantic_context' in p][-1]
    assert restored['TaskTree'] == t.model_tree_rows() and restored['TaskQueues'] == t.model_queue_rows()
    assert audit not in json.dumps(restored)
    assert t.state['attempts']['attempt']['action']['detail'] == audit


def test_compact_replan_node_retains_original_goal_short_history_and_reason(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('A', True)))
    update(t, replan(1, [goal('replacement', True)]))
    node = next(n for n in t.context()['partial_tree'][-1] if n.get('event_type') == 'failed_replan')
    assert node['subgoal'] == 'A' and node['status'] == 'failed_replan'
    assert node['history'] == 'subtree process at level 0' and node['reason'] == 'occluded'
    assert node['failed_node_id'] and node['child_count'] == 0
    assert 'source' not in node and 'evidence' not in node


def test_config_alias_canonicalization_and_base_is_not_a_draft_policy():
    assert validate_config({'mode':'review-stmem','semmem':{'policy':'task-tree'}})['policy'] == 'hierarchical-policy'
    assert validate_config({'mode':'review-stmem','semmem':{'policy':'base-policy'}}) == {'policy':'base-policy'}
    with pytest.raises(ValueError): validate_config({'mode':'review-stmem','semmem':{'policy':'draft-policy'}})


@pytest.mark.xfail(strict=True, reason="Inherited defect, awaiting decision (frozen commits fail the same way): completion is dated 12.0 (packet time), not 10.0 (the delivered STMem slot); may affect pour")
def test_completion_source_uses_frozen_delivered_stmem_slot_not_later_worker_state(tmp_path):
    runtime = make_runtime(tmp_path)
    t = ensure_tree(runtime, packet())
    update(t, prepare())
    runtime.stmem.last_context = {'snapshot_time': 20., 'entities': []}
    frozen = {'provided_at': 10., 'available_refs': [], 'owner_node_id': t.current_id}
    provenance = source({**packet(), 'sim_time_s': 12.}, 'decision', runtime, frozen)
    assert provenance['evidence_time'] == 10.
    value = {'update_id':'done','expected_revision':t.revision,
             'operations':[{**complete(), 'evidence_refs':[]}]}
    t.update(value, source=provenance)
    assert t.state['last_departure_time'] == 10.


@pytest.mark.asyncio
@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server'])
async def test_unlimited_tokens_keeps_projection_contract_and_actual_usage(tmp_path, api):
    from oeh_policy.input_context import validate as validate_input
    runtime = make_runtime(tmp_path, api=api)
    teacher = runtime.cfg['review']['teacher']
    teacher['input_context'] = validate_input({'enforce_budget': False, 'main_call_limit': 1, 'main_call_input_limit': 1})
    teacher['max_input_chars'] = None
    ensure_tree(runtime, packet())
    client = RecordingClient([{'usage': {'input_tokens': 8000000, 'output_tokens': 10}}] * 2)
    brain = TeacherBrain(runtime, client=client)
    assert brain.input_ledger is None and brain.client is client
    for _ in range(2):await brain._call(packet())
    assert len(client.bodies) == 2 and brain.tokens['input'] == 16000000
    assert brain._input_history_tokens > 0
    assert not (tmp_path/'llm-token-budget.json').exists() and not (tmp_path/'input-budget.json').exists()
    assert 'input_context.enforce_budget=false' in brain.prompt
    assert any(event[0] == 'usage' for event in runtime.events)
    packages = text_packages(client.bodies[-1]) if api == 'openai_responses' else [
        json.loads(item['text']) for item in client.bodies[-1]['input'] if item.get('type') == 'text']
    context = [p['state_context'] for p in packages if 'state_context' in p][-1]
    assert context['constraints']['token_allowance'] is None


def test_projection_only_budget_switch_requires_explicit_boolean():
    from oeh_policy.input_context import validate as validate_input
    assert 'enforce_budget' not in validate_input({})  # Old resolved configs retain their identity.
    for value in ['false', 0, None]:
        with pytest.raises(ValueError):validate_input({'enforce_budget': value})


@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server'])
def test_null_character_cap_validates_only_for_explicit_projection_only(api):
    from oeh_policy.contracts import validate_review
    credential = 'api_key_file' if api == 'openai_responses' else 'codex_accounts_file'
    teacher = {'api': api, 'model': 'gpt-6-astra', 'reasoning_effort': 'xhigh',
               credential: '/tmp/fixture-account', 'max_attempts': 1, 'max_input_chars': None,
               'input_context': {'enforce_budget': False}}
    if api == 'openai_responses':
        teacher['prices_usd_per_million'] = {'input': 1., 'cached_input': 1., 'output': 1.}
    assert validate_review({'teacher': teacher})['teacher']['max_input_chars'] is None
    for context in [None, {}, {'enforce_budget': True}]:
        changed = copy.deepcopy(teacher)
        if context is None:changed.pop('input_context')
        else:changed['input_context'] = context
        with pytest.raises(ValueError, match='null max_input_chars'):
            validate_review({'teacher': changed})
    for value in [False, 0, -1, 9999, 800001, '750000']:
        with pytest.raises(ValueError, match='max_input_chars'):
            validate_review({'teacher': {**teacher, 'max_input_chars': value}})
