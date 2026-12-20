"""exp/flywheel-rescue (c), user decision 2026-10-29: OpenWAM-default hybrid on the planner route.

`review.planner_wam_default` adds only a prompt contract; the mechanics are the existing query_wam -> wam and
python_cell. The actual-Kernel test walks one full loop: OpenWAM proposal accepted, next proposal judged
unreasonable -> cell rescue measured with locate -> control handed back -> OpenWAM proposal accepted again.
"""
import asyncio
import importlib.util
import json
import os
from pathlib import Path

import pytest

from oeh_policy import planner_python_cells as cells
from oeh_policy.llm_contract import interaction_contract, planner_wam_default_contract
from oeh_policy.perception import public_locate

from flywheel_harness import CHECK, Planner

SETTINGS = {'sam3_checkpoint': '/fixture/sam3.pt', 'cuda_device': 0}
MEASURE = Path(__file__).resolve().parents[3]/'experiments/flywheel-rescue/operator/measure_calls.py'


def measure_module():
    spec = importlib.util.spec_from_file_location('measure_calls', MEASURE)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('review, message', [
    ({'planner_wam_default': 1}, 'boolean'),
    ({'planner_wam_default': True}, 'planner mode with review.planner_python_cells'),
])
def test_switch_is_validated(review, message):
    with pytest.raises(ValueError, match=message):
        cells.validate_config({'mode': 'planner', 'review': review})


def test_contract_is_opt_in_only():
    for planner in (False, True):
        assert 'OpenWAM leads' not in interaction_contract(planner=planner)
    assert planner_wam_default_contract().startswith('OpenWAM leads in this configuration')
    assert not cells.wam_default({'review': {}})


def test_measure_counts_calls_tokens_wam_and_rescues():
    m = measure_module()
    events = [{'kind': 'usage', 'payload': {'input_tokens': 100, 'cached_input_tokens': 40, 'output_tokens': 10}},
              {'kind': 'usage', 'payload': {'input_tokens': 200, 'cached_input_tokens': None, 'output_tokens': 20}},
              {'kind': 'model_call', 'payload': {'method': 'vla_inference', 'trigger': 'llm_query_wam'}},
              {'kind': 'model_call', 'payload': {'method': 'teacher_responses'}},
              {'kind': 'oeh_receipt', 'payload': {}}, {'kind': 'oeh_receipt', 'payload': {}}]
    stages = [{'kind': 'python_cell_authorized'}, {'kind': 'python_cell_locate'}, {'kind': 'other'}]
    s = m.summarize(events, stages)
    assert s == {'llm_calls': 2, 'input_tokens': 300, 'cached_input_tokens': 40, 'output_tokens': 30,
                 'wam_inferences': 1, 'native_steps': 2, 'rescue_cells': 1, 'locate_calls': 1,
                 'llm_calls_per_native_step': 1.0, 'input_tokens_per_native_step': 150.0}


RESCUE = '''before=robot.locate("shoe")
state=robot.public_state()
check=''' + CHECK + '''
pose=state["current_eef"]["left"]
robot.eef_target("left",[pose["position"][0],pose["position"][1],pose["position"][2]+.002],
    pose["quaternion_wxyz"],steps=1,gripper="keep",assessment=check)
after=robot.locate("shoe")
result={"before":before["centroid_rc"],"after":after["centroid_rc"],"moved":after["centroid_rc"]!=before["centroid_rc"]}
'''


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='actual Rust Kernel explicitly required')
async def test_actual_kernel_wam_default_accept_rescue_handback_loop(tmp_path, config, observation, backend, monkeypatch):
    from test_planner_mode import assessment
    centroids = iter([[100, 200], [96, 200]])
    class Locator(public_locate.PublicRGBLocator):
        def __init__(self, runtime):
            super().__init__(runtime, sam3=object(), locate=lambda p, text, camera, min_score: {
                'found': True, 'camera': camera, 'centroid_rc': next(centroids)})
    monkeypatch.setattr(public_locate, 'PublicRGBLocator', Locator)
    def query(runtime, ident):
        return {'kind': 'query_wam', 'request_id': runtime.review.packet['request_id'], 'query_id': ident,
                'subgoal': 'lift the shoe into the box', 'reason': 'OpenWAM proposes first.'}
    def wam(runtime, first):
        return {'request_id': runtime.review.packet['request_id'], 'mode': 'wam', 'steps': 2,
                'reason': 'The proposal follows the shoe; accept it.', 'candidate_id': runtime.review.candidate_id,
                'assessment': assessment(first=first), 'edit': None, 'target': None}
    plan = {1: lambda r: query(r, 'q1'), 2: lambda r: wam(r, True), 3: lambda r: query(r, 'q2'),
            4: lambda r: {'kind': 'python_cell', 'cell_id': 'rescue-1', 'row_budget': 1, 'code': RESCUE},
            5: lambda r: query(r, 'q3'), 6: lambda r: wam(r, False)}
    h = Planner(tmp_path, config, observation, backend, monkeypatch, lambda n, r: plan[n](r) if n in plan else None,
                planner_wam_default=True, planner_python_cell_locate=SETTINGS)
    runtime = h.runtime
    try:
        await h.start()
        assert 'OpenWAM leads in this configuration' in runtime.teacher.prompt
        for expected in (2, 1, 2):  # WAM chunk, one rescue row, WAM chunk again
            rows = await asyncio.wait_for(runtime.get_action(), 20)
            assert len(rows) == expected
            for row in rows:
                await h.execute([row])
        assert runtime.gate.step == 5 and backend.calls == 3 and len(h.primary.bodies) == 6
        owner = runtime.teacher._planner_cell_owner
        assert owner.cells.records['rescue-1']['result']['value'] == {
            'before': [100, 200], 'after': [96, 200], 'moved': True}
        events = [json.loads(line) for line in (Path(runtime.output)/'events.jsonl').read_text().splitlines()]
        stages = runtime.teacher.context_controller.stage_records.read()
        s = measure_module().summarize(events, stages)
        assert (s['llm_calls'], s['wam_inferences'], s['native_steps'], s['rescue_cells'], s['locate_calls']) == (
            6, 3, 5, 1, 2)
    finally:
        await h.close()
