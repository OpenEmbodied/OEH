import copy

import pytest

from oeh_policy.memory.semmem_context import evidence_slot
from test_task_tree import tree, prepare, complete
from test_task_tree_runtime import make_runtime, packet


@pytest.mark.parametrize('at,accepted', [(1., True), (3., True), (.5, False), (4., False)])
def test_leaf_evidence_is_inside_closed_lifetime(tmp_path, at, accepted):
    t = tree(tmp_path, start_time_s=1.)
    t.update({'update_id': 'prepare', 'expected_revision': 0, 'operations': [prepare()]}, source={'sim_time_s': 1.})
    value = {'update_id': 'complete', 'expected_revision': 1, 'operations': [complete()]}
    source = {'sim_time_s': 3., 'evidence_time': at}
    before = t.path.read_bytes()
    if accepted:
        t.update(value, source=source)
        node = t.state['nodes']['task-0']
        assert node['start_time_s'] <= node['departure']['evidence_provided_at'] <= node['end_time_s']
    else:
        with pytest.raises(ValueError, match='closed'):
            t.update(value, source=source)
        assert t.path.read_bytes() == before


def test_selected_reference_uses_original_time_not_query_view_time(tmp_path):
    t = tree(tmp_path, start_time_s=1.)
    t.update({'update_id': 'p', 'expected_revision': 0, 'operations': [prepare()]}, source={'sim_time_s': 1.})
    value = {'update_id': 'c', 'expected_revision': 1,
             'operations': [{**complete(), 'evidence_refs': ['old-observation']}]}
    source = {'sim_time_s': 3., 'evidence_time': 3., 'available_evidence_refs': ['old-observation'],
              'evidence_reference_times': {'old-observation': .5}}
    with pytest.raises(ValueError, match='closed'):
        t.update(value, source=source)
    source['evidence_time'] = 999.
    source['evidence_reference_times']['old-observation'] = 2.
    t.update(value, source=source)
    assert t.state['nodes']['task-0']['departure']['evidence_provided_at'] == 2.


def test_query_cache_time_cannot_refresh_supplied_evidence(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.stmem.last_context = {'snapshot_time': 999., 'entities': [{'evidence': 'entity-old', 'time': .5}]}
    original = copy.deepcopy(runtime.stmem.last_context)
    fetched = {"spatial": copy.deepcopy(runtime.stmem.last_context), "semantic": None}
    result = evidence_slot(runtime, packet(), fetched=fetched)
    assert result['provided_at'] == packet()['sim_time_s']
    assert result['reference_times_s']['entity-old'] == .5
    assert runtime.stmem.last_context == original
    from oeh_policy.context.semmem_context import model_context
    assert 'reference_times_s' not in model_context(runtime, packet(), fetched=fetched)['evidence']
