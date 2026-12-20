"""Offline planning residence and explicit observation-boundary admission; no effect inference."""
import copy
from types import SimpleNamespace

import pytest
from jsonschema import validate, ValidationError

from oeh_policy.context.leaf_dwell import model_view
from oeh_policy.memory.task_tree_runtime import validate_binding
from oeh_policy.review import _assessment_schema, validate_teacher_response
from test_task_tree import tree, goal, split, prepare, replan, complete
from test_review_guard import guard, packet, student, record, SATISFIED
from test_review_mode import assessment


def mutate(t, *ops, step=10, time=1):
    t.update({'update_id': str(t.revision), 'expected_revision': t.revision, 'operations': list(ops)},
             source={'native_step': step, 'sim_time_s': time})


def view(t, step=25, time=4):
    return model_view(t.state, {'native_step': step, 'sim_time_s': time})


def test_residence_is_persisted_and_wording_preparation_does_not_reset(tmp_path):
    t = tree(tmp_path, start_native_step=0)
    mutate(t, split(goal('reach', True)), step=10, time=1)
    mutate(t, prepare(), step=20, time=3)
    assert view(t)['native_steps_in_leaf'] == 15
    assert view(t)['simulation_seconds_in_leaf'] == 3
    assert view(tree(tmp_path, start_native_step=99)) == view(t)
    before = copy.deepcopy(t.state)
    view(t)
    assert before == t.state


def test_replan_return_resets_visit_without_rewriting_lifecycle(tmp_path):
    t = tree(tmp_path, start_native_step=0)
    mutate(t, split(goal('reach', True)), step=10, time=1)
    mutate(t, replan(), prepare(), step=30, time=3)
    dwell = view(t, step=40, time=4)
    assert dwell['node_id'] == 'task-0'
    assert dwell['native_steps_in_leaf'] == 10 and dwell['simulation_seconds_in_leaf'] == 1
    assert dwell['node_lifecycle_start_time_s'] == 0


def test_sibling_selection_resets_and_terminal_has_no_leaf(tmp_path):
    t = tree(tmp_path)
    mutate(t, split(goal('a', True), goal('b', True)))
    mutate(t, complete(), step=20, time=2)
    assert view(t)['native_steps_in_leaf'] == 5
    mutate(t, complete(), step=25, time=4)
    assert view(t) is None


@pytest.mark.parametrize('coordinates', [{}, {'native_step': True, 'sim_time_s': float('nan')},
                                        {'native_step': 1, 'sim_time_s': .5}])
def test_unknown_invalid_or_backward_coordinates_never_invent_dwell(tmp_path, coordinates):
    t = tree(tmp_path)
    mutate(t, prepare(), step=10, time=1)
    # Root anchor started with unknown native step and sim zero; set current visit explicitly.
    t.state['current_leaf_entry'] = {'node_id': t.current_id, 'native_step': 10, 'sim_time_s': 1}
    result = model_view(t.state, coordinates)
    assert result['native_steps_in_leaf'] is None and result['simulation_seconds_in_leaf'] is None


def test_legacy_and_unprepared_or_absent_policy_keep_unknown(tmp_path):
    t = tree(tmp_path)
    assert view(t) is None and model_view(None, {}) is None
    mutate(t, prepare())
    del t.state['current_leaf_entry']
    result = view(t)
    assert result['entry_native_step'] is None and result['simulation_seconds_in_leaf'] is None
    assert result['node_lifecycle_start_time_s'] == 0


def test_optional_schema_preserves_legacy_and_restricts_boundary():
    original = assessment()
    validate(original, _assessment_schema(leaf_boundary=True))
    for marker in [None, {'node_id': 'task-0', 'reason': 'Stop before entering the placement leaf.'}]:
        validate({**original, 'leaf_boundary': marker}, _assessment_schema(leaf_boundary=True))
    with pytest.raises(ValidationError):
        validate({**original, 'leaf_boundary': {'node_id': 'task-0'}}, _assessment_schema(leaf_boundary=True))
    assert 'anyOf' not in _assessment_schema()
    from oeh_policy.context.action_contract import memory_tool
    from oeh_policy.review import tool_spec
    enabled = memory_tool(tool_spec(), task_tree=True)['parameters']['properties']['action']['anyOf'][0]
    assert 'anyOf' in enabled['properties']['assessment']
    base = memory_tool(tool_spec())['parameters']['properties']['action']['anyOf'][0]
    assert 'anyOf' not in base['properties']['assessment']


@pytest.mark.parametrize('options', [{'full_chunk': True}, {'min_student_steps': 16},
                                     {'full_chunk': True, 'min_student_steps': 16}])
def test_bound_leaf_marker_allows_short_prefix_but_unattested_marker_does_not(tmp_path, options):
    t = tree(tmp_path)
    mutate(t, prepare())
    runtime = SimpleNamespace(task_tree=t)
    g = guard(**options)
    g.at_packet(packet(0))
    p = packet(1, previous=record(0, 'student', 32, status='progressing'))
    g.at_packet(p)
    response = {**student(8), 'request_id': p['request_id'], 'assessment': assessment(),
                '_leaf_boundary_validated': True, 'reason': 'Observe before entering the next leaf.'}
    limits = {'student_max_steps': 32, 'correction_max_steps': 5, 'home_max_steps': 32}
    decision = validate_teacher_response(response, p, limits)
    assert '_leaf_boundary_validated' not in decision
    assert g.check(p['request_id'], decision, SATISFIED) is not None
    response['assessment']['leaf_boundary'] = {'node_id': t.current_id, 'reason': 'Observe before next semantic leaf.'}
    decision = validate_teacher_response(response, p, limits)
    assert g.check(p['request_id'], decision, SATISFIED) is not None
    validate_binding(runtime, {'node_id': t.current_id, 'revision': t.revision}, decision)
    assert g.check(p['request_id'], decision, SATISFIED) is None
    for invalid in [SimpleNamespace(task_tree=None), SimpleNamespace(task_tree=tree(tmp_path / 'unprepared'))]:
        with pytest.raises(ValueError, match='prepare'):
            validate_binding(invalid, {'node_id': invalid.task_tree.current_id, 'revision': invalid.task_tree.revision} if invalid.task_tree else None, decision)
    decision['leaf_boundary']['node_id'] = 'stale-leaf'
    with pytest.raises(ValueError, match='prepare'):
        validate_binding(runtime, {'node_id': t.current_id, 'revision': t.revision}, decision)
    assert '_leaf_boundary_validated' not in decision


def test_leaf_marker_does_not_bypass_release_check(tmp_path):
    t = tree(tmp_path)
    mutate(t, prepare())
    g = guard(full_chunk=True, min_student_steps=24)
    p = packet(1, ledger=(.5, 1.), openings=[(.3, 1.)] * 3 + [(.62, 1.)] * 29)
    g.at_packet(p)
    decision = {**student(8), 'leaf_boundary': {'node_id': t.current_id, 'reason': 'Boundary ahead.'}}
    validate_binding(SimpleNamespace(task_tree=t), {'node_id': t.current_id, 'revision': t.revision}, decision)
    assert g.check(p['request_id'], decision, SATISFIED)[0] == 'release_check'


def test_canonical_leaf_guidance_only_in_hierarchical_contract():
    from oeh_policy.llm_contract import interaction_contract
    assert 'Current-leaf residence' in interaction_contract(task_tree=True)
    assert 'Current-leaf residence' not in interaction_contract()


def test_leaf_dwell_reaches_semantic_context_and_bounded_projection(tmp_path):
    from oeh_policy.context.semmem_context import model_context
    from oeh_policy.context.input_context import packet as project
    t = tree(tmp_path, start_native_step=0)
    mutate(t, prepare())
    p = {'instruction': 'original task', 'native_step': 20, 'sim_time_s': 3,
         'finish_budget': {'reserve': 10}, 'student_instruction': {'input': 'original task'}}
    runtime = SimpleNamespace(cfg={'semmem': {'policy': 'hierarchical-policy'}}, episode_id='episode')
    context = model_context(runtime, p, evidence={}, fetched={'semantic': t.state})
    assert context['current_leaf_dwell']['native_steps_in_leaf'] == 20
    bounded = project({**p, 'semantic_context': context}, 32)
    assert bounded['semantic_context']['current_leaf_dwell'] == context['current_leaf_dwell']
    assert bounded['finish_budget'] == p['finish_budget']
    assert bounded['student_instruction'] == p['student_instruction']


def test_bridge_rejects_leaf_marker_without_tree():
    import json
    from oeh_policy.teacher_bridge import TeacherBridge
    bridge = TeacherBridge.__new__(TeacherBridge)
    p = packet(1)
    bridge.packets = {p['request_id']: p}
    bridge.runtime = SimpleNamespace(review=SimpleNamespace(), cfg={},
        method=SimpleNamespace(limits={'student_max_steps': 32, 'correction_max_steps': 5, 'home_max_steps': 32}),
        final_home_steps=0, emit=lambda *args: None)
    response = {**student(8), 'request_id': p['request_id'], 'reason': 'Observe boundary.',
                'assessment': {**assessment(), 'leaf_boundary': {'node_id': 'task-0', 'reason': 'Boundary.'}}}
    result = bridge._validate(p['request_id'], json.dumps(response))
    assert result['valid'] is False and 'prepared task-tree leaf' in result['error']
