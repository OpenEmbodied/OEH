"""Reset retains executed receipts from current-node start, with full-history safety checks."""
import copy
import json

import pytest
from jsonschema import validate

from oeh_policy.context.action_contract import control_schema
from oeh_policy.context.reset_seed import action_evidence, execution_window
from test_stage_reset_policy import setup, ready, control


def histories(runtime):
    h = runtime.memory.action_history
    def run(exec_id, start, end):
        h.record('admitted', request_id='r', exec_id=exec_id, time_s=start,
                 proposed_rows=[{'never_model_history': 'unexecuted candidate tail'}], params={'future': 'intent'})
        h.record('receipt', request_id='r', exec_id=exec_id, time_s=end, mode='student',
                 receipt={'executed_steps': 1}, acknowledged_rows=[{'executed': exec_id}, {'extra': 'not acknowledged'}])
    run('old', .1, .2)
    run('cross', .5, 1.5)
    run('unknown', None, None)
    run('later', 2., 3.)
    h.record('operation', request_id='r', time_s=4., proposed_action='unexecuted operation')
    h.record('candidate', request_id='r', time_s=5., raw_actions=['unexecuted future'])
    return h


@pytest.mark.asyncio
async def test_default_node_window_only_receipts_and_boundary_unknown_coverage(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    histories(runtime)
    evidence = await action_evidence(runtime)
    assert evidence['window']['current_node_start_time_s'] == 1.
    assert evidence['window']['start_time_s'] == 1.
    assert [r['evidence']['exec_id'] for r in evidence['records']] == ['cross', 'unknown', 'later']
    assert all(r['stage'] == 'receipt' and len(r['evidence']['acknowledged_rows']) == 1 for r in evidence['records'])
    assert 'unexecuted' not in json.dumps(evidence['records'])
    assert evidence['records'][0]['coverage']['overlaps_start_boundary'] is True
    assert evidence['records'][1]['coverage']['time_unknown'] is True
    assert all(r['coverage']['row_times_available'] is False for r in evidence['records'])
    assert evidence['window']['unknown_time_receipt_sequences'] == [5]
    assert evidence['window']['boundary_chunk_sequences'] == [3]
    assert not evidence['unresolved_admissions'] and not evidence['unknown_interruptions']


@pytest.mark.asyncio
async def test_llm_can_keep_earlier_but_never_drop_current_node_history(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    histories(runtime)
    earlier = await action_evidence(runtime, start_time_s=0.)
    assert [r['evidence']['exec_id'] for r in earlier['records']] == ['old', 'cross', 'unknown', 'later']
    assert earlier['window']['requested_start_time_s'] == 0.
    with pytest.raises(ValueError, match='later than current node'):
        await action_evidence(runtime, start_time_s=1.01)
    for invalid in [True, -1, float('nan'), float('inf'), '0']:
        with pytest.raises(ValueError, match='finite nonnegative'):
            await action_evidence(runtime, start_time_s=invalid)


@pytest.mark.asyncio
async def test_legacy_unknown_node_time_retains_all_and_does_not_invent_start(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    state = copy.deepcopy(runtime.task_tree.state)
    state.pop('current_leaf_entry')
    state['nodes']['task-0']['start_time_s'] = None
    runtime.task_tree._commit(state)
    histories(runtime)
    evidence = await action_evidence(runtime)
    assert evidence['window']['start_time_s'] is None and len(evidence['records']) == 4
    assert evidence['window']['start_basis'] == 'unknown_keep_all'
    with pytest.raises(ValueError):
        await execution_window(runtime, .1)


@pytest.mark.asyncio
async def test_full_history_unknown_and_unmatched_execution_protect_outside_window(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    history = runtime.memory.action_history
    history.record('admitted', request_id='r', exec_id='old-unresolved', time_s=.1, proposed_rows=['not selected'])
    history.record('interrupted', request_id='r', exec_id='old-unknown', time_s=.2, actual_receipt_known=False)
    result = await action_evidence(runtime)
    assert result['records'] == []
    assert result['unresolved_admissions'][0]['evidence']['exec_id'] == 'old-unresolved'
    assert result['unknown_interruptions'][0]['evidence']['exec_id'] == 'old-unknown'


@pytest.mark.asyncio
async def test_control_reminder_schema_and_too_late_start_rejected_without_reset(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    text = json.dumps(client.bodies)
    assert 'execution_history_retention' in text and 'current_node_start_time_s' in text
    assert 'never later' in text
    value = control(p)
    value['action']['execution_history_start_time_s'] = 2.
    validate(value['action'], control_schema())
    before = len(c.stage_records.rows)
    with pytest.raises(ValueError, match='later than current node'):
        await c.dispatch_actions(brain, value, p, cid, {'count': 0}, 4)
    assert len(c.stage_records.rows) == before
    client.reset_context.assert_not_called()


@pytest.mark.asyncio
async def test_explicit_earlier_window_survives_seed_revalidation_and_receipt(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    histories(runtime)
    c, cid = await ready(brain, p)
    value = control(p)
    value['action']['execution_history_start_time_s'] = 0.
    await c.dispatch_actions(brain, value, p, cid, {'count': 0}, 4)
    assert c.stage_seed['history']['window']['requested_start_time_s'] == 0.
    assert c.stage_seed['history']['window']['start_time_s'] == 0.
    assert len(c.stage_seed['history']['records']) == 4
    await brain._call(p)
    assert c.thread_id == 'new' and c.awaiting_delivery is False
    assert c.stage_records.read(kind='reset_committed')[-1]['payload']['execution_history_window']['start_time_s'] == 0.


@pytest.mark.asyncio
async def test_current_visit_anchor_wins_and_legacy_lifecycle_fallback_only_keeps_more(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    state = copy.deepcopy(runtime.task_tree.state)
    state['nodes']['task-0']['start_time_s'] = 0.
    runtime.task_tree._commit(state)
    histories(runtime)
    current = await action_evidence(runtime)
    assert current['window']['start_basis'] == 'current_node_entry'
    assert current['window']['start_time_s'] == 1. and len(current['records']) == 3
    state = copy.deepcopy(runtime.task_tree.state)
    state.pop('current_leaf_entry')
    runtime.task_tree._commit(state)
    legacy = await action_evidence(runtime)
    assert legacy['window']['start_basis'] == 'earlier_node_lifecycle_fallback'
    assert legacy['window']['start_time_s'] == 0. and len(legacy['records']) == 4


@pytest.mark.asyncio
async def test_known_interruption_requires_archived_receipt_not_just_boolean(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    h = runtime.memory.action_history
    h.record('admitted', request_id='r', exec_id='x', time_s=.1, proposed_rows=['never infer these'])
    h.record('interrupted', request_id='r', exec_id='x', time_s=.2, actual_receipt_known=True)
    missing = await action_evidence(runtime)
    assert missing['records'] == []
    assert missing['unknown_interruptions'][0]['coverage_issue'] == 'known_runtime_receipt_not_archived'
    # Existing native path archives the actual receipt separately before the known interruption.
    h.record('receipt', request_id='r', exec_id='x', time_s=2., receipt={'executed_steps': 1},
             acknowledged_rows=[{'actual': 'x'}])
    known = await action_evidence(runtime)
    assert not known['unknown_interruptions'] and len(known['records']) == 1


@pytest.mark.asyncio
async def test_embedded_real_interrupted_receipt_kept_and_missing_rows_not_invented(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    h = runtime.memory.action_history
    h.record('admitted', request_id='r', exec_id='x', time_s=.1, proposed_rows=['never infer these'])
    h.record('interrupted', request_id='r', exec_id='x', time_s=2., actual_receipt_known=True,
             receipt={'executed_steps': 3}, acknowledged_rows=[{'actual': 'one recorded row'}])
    evidence = await action_evidence(runtime)
    assert not evidence['unknown_interruptions'] and not evidence['unresolved_admissions']
    row = evidence['records'][0]
    assert row['stage'] == 'receipt' and row['source_stage'] == 'interrupted'
    assert row['coverage']['acknowledged_rows_available'] is False
    assert row['coverage']['acknowledged_rows_recorded'] == 1
    assert row['coverage']['executed_steps_recorded'] == 3
    assert len(row['evidence']['acknowledged_rows']) == 1
    assert 'never infer' not in json.dumps(row)


@pytest.mark.asyncio
async def test_window_source_revision_change_rejected_by_helper(tmp_path, monkeypatch):
    from oeh_policy.context.memory_routes import memory_access
    runtime, p, client, brain = setup(tmp_path)
    api = memory_access(runtime)
    runtime.memory_api = api
    original = api.read_snapshot
    reads = 0
    async def changed(module):
        nonlocal reads
        result = await original(module)
        if module == 'semmem':
            reads += 1
            if reads > 1:
                result['snapshot']['revision'] += 1
        return result
    monkeypatch.setattr(api, 'read_snapshot', changed)
    with pytest.raises(ValueError, match='node window changed'):
        await action_evidence(runtime)
