"""exp/flywheel-rescue (a): configurable longer Python cells, default = MooNightXu's cap4.

`review.planner_python_cell_rows` absent keeps every schema/prompt/limit of the
cap4 proof. Set to 5..32 it reserves the whole total against remaining Native
rows at cell start, keeps each primitive at the per-command correction cap and
the INITIAL envelope, and journals host-side accumulation metrics
(DESIGN_DELTA.md preconditions 1-5; 6 = this CPU/real-Kernel evidence only).
"""
import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from oeh_policy.code_execution.planner_cell_owner import (CellConfig, LONG_FEATURE, LONG_ROWS_CEILING,
                                                          cell_action_schema)
from oeh_policy.llm_contract import interaction_contract, planner_python_cells_contract
from oeh_policy import planner_python_cells as cells


def planner_cfg(**review):
    return {'mode': 'planner', 'review': {'planner_python_cells': True, **review}}


def test_absent_rows_keep_cap4_schema_contract_and_cell_config():
    default = planner_cfg()
    assert cells.max_rows(default) == 4 and cells.max_rows({'review': {}}) == 4
    assert cells.action_schema(default) == cells.action_schema() == cell_action_schema()
    assert planner_python_cells_contract(default) == planner_python_cells_contract()
    assert 'total0..4 Native rows' in planner_python_cells_contract(default)
    for planner in (False, True):
        assert 'Long cells' not in interaction_contract(planner=planner)
    assert CellConfig().long_cells is False and CellConfig(enabled=True).long is False
    with pytest.raises(ValueError, match='cap4'):
        CellConfig(enabled=True, max_cell_rows=32).validate()


@pytest.mark.parametrize('rows', [8, LONG_ROWS_CEILING])
def test_long_rows_render_their_total_and_the_long_contract_once(rows):
    cfg = planner_cfg(planner_python_cell_rows=rows)
    assert cells.action_schema(cfg)['properties']['row_budget']['maximum'] == rows
    text = planner_python_cells_contract(cfg)
    assert 'total0..{} Native rows'.format(rows) in text and 'total0..4' not in text
    assert 'limited to four total rows' not in text
    assert text.count('Long cells (configured total up to {} Native rows)'.format(rows)) == 1
    assert '{rows}' not in text
    CellConfig(enabled=True, max_cell_rows=rows, long_cells=True).validate()


@pytest.mark.parametrize('review, message', [
    ({'planner_python_cell_rows': 8}, 'requires review.planner_python_cells'),
    ({'planner_python_cells': True, 'planner_python_cell_rows': 33}, '4..32'),
    ({'planner_python_cells': True, 'planner_python_cell_rows': 3}, '4..32'),
    ({'planner_python_cells': True, 'planner_python_cell_rows': 8.0}, '4..32'),
    ({'planner_python_cells': True, 'planner_python_cell_rows': True}, '4..32'),
])
def test_rows_config_is_validated_before_any_other_cell_precondition(review, message):
    with pytest.raises(ValueError, match=message):
        cells.validate_config({'mode': 'planner', 'review': review})


@pytest.mark.parametrize('rows, long, message', [(5, False, 'cap4'), (4, True, '5..32'), (33, True, '5..32'),
                                                (8.0, True, 'typed'), (8, 1, 'typed')])
def test_cell_config_needs_explicit_long_opt_in_and_a_long_total(rows, long, message):
    with pytest.raises(ValueError, match=message):
        CellConfig(enabled=True, max_cell_rows=rows, long_cells=long).validate()


def test_action_row_budget_bound_follows_config_with_the_cap4_message_unchanged():
    def runtime(**review):
        return SimpleNamespace(cfg=planner_cfg(**review), teacher=None)
    action = {'kind': 'python_cell', 'cell_id': 'c', 'code': 'result=1', 'row_budget': 5}
    with pytest.raises(ValueError, match=r'^Python-cell v1 total row budget is 0\.\.4$'):
        cells.validate_action(runtime(), action, {'after_action': []})
    cells.validate_action(runtime(planner_python_cell_rows=8), action, {'after_action': []})
    with pytest.raises(ValueError, match=r'0\.\.8$'):
        cells.validate_action(runtime(planner_python_cell_rows=8), {**action, 'row_budget': 9}, {'after_action': []})


from flywheel_harness import CHECK, Planner, hold


def long_program(cap, moves):
    # One over-cap primitive and one outside-envelope primitive are rejected
    # before admission (zero rows); then `moves` one-row primitives execute.
    return '''log=[]
state=robot.public_state()
q=state["current_eef"]["left"]["quaternion_wxyz"]
p0=state["current_eef"]["left"]["position"]
check=''' + CHECK + '''
try:
    robot.eef_target("left",[p0[0]+.002,p0[1],p0[2]],q,steps=''' + str(cap + 1) + ''',gripper="keep",assessment=check)
except RuntimeError:
    log.append("over_cap_rejected")
try:
    robot.eef_target("left",[p0[0]+.2,p0[1],p0[2]],q,steps=1,gripper="keep",assessment=check)
except RuntimeError:
    log.append("outside_initial_envelope_rejected")
for index in range(''' + str(moves) + '''):
    state=robot.public_state()
    check=''' + CHECK + '''
    pose=state["current_eef"]["left"]["position"]
    receipt=robot.eef_target("left",[pose[0]+.002,pose[1],pose[2]],q,steps=1,gripper="keep",assessment=check)
    log.append(receipt["native_step"])
result=log
'''


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='actual Rust Kernel explicitly required')
@pytest.mark.parametrize('outcome', ['long', 'reserve_exceeds_remaining_native'])
async def test_long_cell_actual_kernel_reserves_total_keeps_cap_and_envelope_and_measures(
        tmp_path, config, observation, backend, monkeypatch, outcome):
    from oeh_policy.planner_code import cap as primitive_cap
    moves = 6
    def script(number, runtime):
        if number == 1:
            return {'kind': 'python_cell', 'cell_id': 'long-cell', 'row_budget': 8,
                    'code': long_program(primitive_cap(runtime.method.limits), moves)}
        return hold(runtime, first=outcome != 'long') if number == 2 else None
    review = dict(planner_python_cell_rows=16)
    if outcome == 'reserve_exceeds_remaining_native':
        review['native_step_limit'] = 6
    h = Planner(tmp_path, config, observation, backend, monkeypatch, script, **review)
    runtime, primary = h.runtime, h.primary
    try:
        await h.start()
        if outcome == 'reserve_exceeds_remaining_native':
            # 8 > 6 remaining original Native rows: refused at authorization, no
            # cell worker computation or row; the next explicit primary motion runs.
            rows = await asyncio.wait_for(runtime.get_action(), 20)
            owner = runtime.teacher._planner_cell_owner
            assert len(primary.bodies) == 2 and runtime.teacher.invalid == 1
            assert owner.authorization is None and owner.cells.records == {}
            assert not runtime.teacher.context_controller.stage_records.read(kind='python_cell_authorized')
            await h.execute(rows)
            assert runtime.gate.step == 1
            return
        for index in range(moves):
            rows = await asyncio.wait_for(runtime.get_action(), 20)
            owner = runtime.teacher._planner_cell_owner
            assert len(rows) == 1 and len(primary.bodies) == 1  # 8 > cap4 rows inside ONE primary decision
            await h.execute(rows)
        rows = await asyncio.wait_for(runtime.get_action(), 20)
        assert runtime.gate.step == moves and len(primary.bodies) == 2
        records = runtime.teacher.context_controller.stage_records
        [authorized] = records.read(kind='python_cell_authorized')
        assert authorized['payload']['feature'] == LONG_FEATURE and authorized['payload']['max_cell_rows'] == 16
        rejected = records.read(kind='python_cell_primitive_rejected')
        assert len(rejected) == 2 and all(r['payload']['executed_rows'] == 0 for r in rejected)
        result = owner.cells.records['long-cell']['result']['value']
        assert result == ['over_cap_rejected', 'outside_initial_envelope_rejected', *range(1, moves+1)]
        [metrics] = records.read(kind='python_cell_metrics')
        m = metrics['payload']
        assert m['acknowledged_rows'] == moves == m['primitives'] and m['packets_during_cell'] == moves+1
        assert m['accumulated_input_estimate'] is None or m['accumulated_input_estimate'] > 0
        assert sum(e['kind'] == 'python_cell_derived_authority' for e in records.read()) == moves
        assert 'python_cell_result' in json.dumps(primary.bodies[1])
        await h.execute(rows)
        assert runtime.gate.step == moves+1 and backend.calls == 0
    finally:
        await h.close()
