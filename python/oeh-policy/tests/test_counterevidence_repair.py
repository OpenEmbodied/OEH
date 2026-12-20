"""Later counterevidence preserves historical claims and creates a separate repair plan."""
import copy

import pytest
from jsonschema import validate, ValidationError

from oeh_policy.memory.task_tree_runtime import update_schema
from oeh_policy.memory.task_tree import TaskTree
from oeh_policy.context.reset_seed import current_plan
from test_task_tree import tree, update, split, goal, complete


def fixture(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('place', True), goal('verify then continue', True)))
    placed = t.current_id
    update(t, complete())
    return t, placed


def op(t, target):
    return {'operation': 'counterevidence', 'node_id': t.current_id, 'completed_node_id': target,
            'condition_status': 'contradicted', 'summary': 'Current view shows the previously placed object outside its goal.',
            'evidence_refs': [], 'repair': goal('restore placement then verify', True),
            'resume': goal('resume original verification and subsequent work', True)}


def test_preserves_completed_claim_and_repairs_under_current_target(tmp_path):
    t, target = fixture(tmp_path)
    old = copy.deepcopy(t.state['nodes'][target])
    owner = t.current_id
    operation = op(t, target)
    update(t, operation)
    assert t.state['nodes'][target] == old
    repair = t.state['nodes'][t.current_id]
    event = t.state['nodes'][repair['counterevidence_event_id']]
    assert repair['node_id'] != target and repair['parent_id'] == owner
    assert event['parent_id'] == owner and event['completed_node_id'] == target
    assert event['condition_status'] == 'contradicted' and event['evidence']['verified'] is False
    assert t.state['queues'][-2]['node_ids'] == [owner]
    assert target not in t.state['queues'][-1]['node_ids']
    assert event['node_id'] == t.context()['EventQueue'][0]['node_id']
    restored = tree(tmp_path)
    assert restored.state == t.state
    update(t, complete())
    assert t.state['nodes'][target] == old
    assert t.current_id == event['resume_node_id']
    assert t.state['nodes'][owner]['status'] == 'in_progress'
    update(t, complete())
    assert t.current_id is None


@pytest.mark.parametrize('change', [{'completed_node_id': 'missing'}, {'completed_node_id': 'task-2'},
                                  {'condition_status': 'physically_verified_false'}, {'extra': 1},
                                  {'evidence_refs': ['not-delivered']}])
def test_invalid_counterevidence_is_atomic(tmp_path, change):
    t, target = fixture(tmp_path)
    before = t.path.read_bytes()
    with pytest.raises((ValueError, ValidationError)):
        update(t, {**op(t, target), **change})
    assert t.path.read_bytes() == before


def test_strict_schema_and_old_completion_schema_unchanged(tmp_path):
    t, target = fixture(tmp_path)
    operation = op(t, target)
    value = {'update_id': 'new', 'expected_revision': t.revision, 'operations': [operation]}
    validate(value, update_schema())
    for field in operation:
        with pytest.raises(ValidationError):
            validate({**value, 'operations': [{k: v for k, v in operation.items() if k != field}]}, update_schema())
    validate({**value, 'operations': [complete()]}, update_schema())


def test_max_depth_failure_rolls_back_event_and_repair(tmp_path):
    t = tree(tmp_path, max_depth=1)
    update(t, split(goal('a', True), goal('b', True)))
    target = t.current_id
    update(t, complete())
    before = t.path.read_bytes()
    with pytest.raises(ValueError, match='max_depth'):
        update(t, op(t, target))
    assert t.path.read_bytes() == before


def test_counterevidence_and_repair_links_visible_in_queries_and_reset_projection(tmp_path):
    t, target = fixture(tmp_path)
    update(t, op(t, target))
    repair = t.model_node(t.current_id)
    event = t.model_event_queue()[-1]
    assert repair['completed_node_id'] == target
    assert event['repair_node_id'] == repair['node_id']
    assert event['completed_node_id'] == target
    seed = current_plan(t.context(full=True), t.state)
    assert seed['EventQueue'][-1] == event
    assert seed['current_task']['counterevidence_event_id'] == event['node_id']


def test_after_terminal_completion_cannot_reopen_history(tmp_path):
    t, target = fixture(tmp_path)
    update(t, complete())
    before = t.path.read_bytes()
    with pytest.raises(ValueError, match='already reported achieved'):
        update(t, {**op(t, target), 'node_id': 'current'})
    assert t.path.read_bytes() == before


def test_current_root_can_repair_historical_structural_completion(tmp_path):
    from test_task_tree import replan, prepare
    t = tree(tmp_path)
    update(t, split(goal('group'), goal('next', True)), split(goal('placed', True)))
    target = t.state['nodes'][t.current_id]['parent_id']
    update(t, complete())
    assert t.state['nodes'][target]['completion']['judge'] == 'structural_child_completion'
    update(t, replan(), prepare())
    assert t.current_id == 'task-0'
    historical = copy.deepcopy(t.state['nodes'][target])
    update(t, {**op(t, target), 'condition_status': 'no_longer_supported'})
    assert t.state['nodes'][target] == historical
    assert t.state['nodes'][t.current_id]['parent_id'] == 'task-0'
    assert t.model_event_queue()[-1]['condition_status'] == 'no_longer_supported'
    assert t.query('subtree', target)['nodes'][0]['completion']['judge'] == 'structural_child_completion'
    # Retired target is still queryable, and event/repair references survive current-plan filtering.
    seed = current_plan(t.context(full=True), t.state)
    assert seed['EventQueue'][-1]['completed_node_id'] == target
    assert seed['current_task']['completed_node_id'] == target


@pytest.mark.parametrize('source', [
    {'sim_time_s': 3., 'observation_time_s': 4.},
    {'sim_time_s': 3., 'observation_time_s': 3., 'available_evidence_refs': ['image'],
     'evidence_owner': 'task-1', 'evidence_time': 3.},
])
def test_future_time_or_previous_owner_counterevidence_rejected(tmp_path, source):
    t, target = fixture(tmp_path)
    operation = op(t, target)
    if source.get('available_evidence_refs'):
        operation['evidence_refs'] = ['image']
    before = t.path.read_bytes()
    with pytest.raises(ValueError):
        t.update({'update_id': 'invalid-observation', 'expected_revision': t.revision, 'operations': [operation]},
                 source=source)
    assert t.path.read_bytes() == before


def test_cited_counterevidence_keeps_observation_time_and_replay_is_idempotent(tmp_path):
    t, target = fixture(tmp_path)
    owner = t.current_id
    operation = {**op(t, target), 'evidence_refs': ['current-image']}
    value = {'update_id': 'counter-current-view', 'expected_revision': t.revision, 'operations': [operation]}
    source = {'sim_time_s': 4., 'observation_time_s': 3., 'evidence_time': 3., 'evidence_owner': owner,
              'available_evidence_refs': ['current-image'], 'evidence_reference_times': {'current-image': 3.},
              'observation_id': 'frame-3', 'native_step': 100}
    first = t.update(value, source=source)
    before = t.path.read_bytes()
    assert t.update(value, source={**source, 'sim_time_s': 5.}) == first
    assert t.path.read_bytes() == before
    event = t.model_event_queue()[-1]
    assert event['start_time_s'] == 3. and event['end_time_s'] == 3.
    assert event['evidence']['evidence_refs'] == ['current-image']
    assert event['evidence']['verified'] is False
    assert t.state['current_leaf_entry']['native_step'] == 100
