"""exp/flywheel-rescue (b): read-only `robot.locate` inside planner Python cells.

Off (no `review.planner_python_cell_locate`): `robot.locate` is refused by the same host validation as before.
On: the cell's RPC reaches a host PublicRGBLocator that sees only the projected public observation (three RGB
images + pinned EEF state) with colour_only forced; it moves nothing, uses no Native row and is journaled.
"""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy.code_execution.planner_cells import LOCATE_METHODS, METHODS, PlannerCells, validate_source
from oeh_policy.contracts import CAMERAS, STATE
from oeh_policy.llm_contract import interaction_contract, planner_python_cells_contract
from oeh_policy.perception import public_locate

from flywheel_harness import CHECK, Planner, hold
from test_planner_python_cell_production import next_message

SETTINGS = {'sam3_checkpoint': '/fixture/sam3.pt', 'cuda_device': 0}


def test_off_keeps_the_cap4_language_boundary_and_contract():
    with pytest.raises(ValueError, match='unsupported cell attribute: locate'):
        validate_source('robot.locate("cup")')
    validate_source('robot.locate("cup")', LOCATE_METHODS)
    with pytest.raises(ValueError, match='method set'):
        PlannerCells('/never-created', enabled=True, methods=METHODS | {'other'})
    assert planner_python_cells_contract({'review': {'planner_python_cells': True}}) == planner_python_cells_contract()
    text = planner_python_cells_contract({'review': {'planner_python_cells': True, 'planner_python_cell_locate': SETTINGS}})
    assert text.count('robot.locate(text_prompt') == 1
    for planner in (False, True):
        assert 'robot.locate' not in interaction_contract(planner=planner)


@pytest.mark.parametrize('review, message', [
    ({'planner_python_cell_locate': SETTINGS}, 'requires review.planner_python_cells'),
    ({'planner_python_cells': True, 'planner_python_cell_locate': {'sam3_checkpoint': 'x'}}, 'exactly'),
    ({'planner_python_cells': True, 'planner_python_cell_locate': {**SETTINGS, 'depth': True}}, 'exactly'),
    ({'planner_python_cells': True, 'planner_python_cell_locate': {**SETTINGS, 'cuda_device': -1}}, 'exactly'),
])
def test_config_is_validated(review, message):
    with pytest.raises(ValueError, match=message):
        public_locate.validate_config({'review': review})


@pytest.mark.parametrize('params', [{'text_prompt': 'cup'}, {'text_prompt': '', 'camera': 'cam_head', 'min_score': .2},
    {'text_prompt': 'cup', 'camera': 'depth_cam', 'min_score': .2}, {'text_prompt': 'cup', 'camera': 'cam_head', 'min_score': 2},
    {'text_prompt': 'cup', 'camera': 'cam_head', 'min_score': True}])
def test_locate_parameters_are_exact(params):
    with pytest.raises(ValueError):
        public_locate.validate_params(params)


def raw_observation():
    """A source observation carrying fields that must never reach locate."""
    vision = {c: {'color': np.full((8, 8, 3), i, np.uint8), 'depth': np.ones((8, 8)), 'segmentation': np.ones((8, 8)),
                  'stmem_calibration': {'K': [1]}} for i, c in enumerate(CAMERAS)}
    state = {k: np.zeros(7 if k.endswith('_pose') else 1) for k in STATE}
    state.update(left_arm_joint_state=np.zeros(6), object_pose=np.ones(7))
    return {'vision': vision, 'state': state, 'native_success': True, 'object_states': {'cup': [0, 0, 0]}}


def test_public_observation_carries_only_rgb_and_pinned_eef_state():
    obs = public_locate.public_observation(raw_observation())
    assert set(obs) == {'vision', 'state'} and set(obs['vision']) == set(CAMERAS)
    assert all(set(v) == {'color'} for v in obs['vision'].values()) and set(obs['state']) == set(STATE)


def test_locator_forces_colour_only_and_bounds_its_plain_result():
    seen = []
    def locate(primitives, text_prompt, camera, min_score):
        obs = primitives.env.get_obs()
        seen.append((primitives.colour_only, set(obs), {k: set(v) for k, v in obs['vision'].items()}, set(obs['state'])))
        return {'found': np.bool_(True), 'score': np.float32(.75), 'centroid_rc': np.array([3, 4])}
    runtime = SimpleNamespace(observation=raw_observation(), cfg={'review': {'planner_python_cell_locate': SETTINGS}})
    result = public_locate.PublicRGBLocator(runtime, sam3=object(), locate=locate)(
        {'text_prompt': 'cup', 'camera': 'cam_left_wrist', 'min_score': .3})
    assert result['found'] is True and result['score'] == pytest.approx(.75) and result['centroid_rc'] == [3, 4]
    assert result['protocol'] == public_locate.PROTOCOL and json.dumps(result)
    assert seen == [(True, {'vision', 'state'}, {c: {'color'} for c in CAMERAS}, set(STATE))]
    big = public_locate.PublicRGBLocator(runtime, sam3=object(), locate=lambda *a, **k: {'x': 'y'*9000})
    with pytest.raises(ValueError, match='bounded'):
        big({'text_prompt': 'cup', 'camera': 'cam_head', 'min_score': .3})


def test_real_pyrualean_locate_runs_on_public_rgb_with_a_stub_segmenter():
    tools = pytest.importorskip('pyrualean.hosts.robodojo_tools')
    from pyrualean.hosts import robodojo_sight as sight
    head = sight.head_view()
    class Stub:
        calls = []
        def segment(self, image, *, text_prompt=None, point=None, min_score=.2, **_):
            self.calls.append(np.asarray(image).shape)
            mask = np.zeros(np.asarray(image).shape[:2], bool); mask[100:140, 200:260] = True
            return SimpleNamespace(found=True, mask=mask, score=.9, box=None)
    pose = [0.2, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]
    shapes = {'cam_head': head.shape, 'cam_left_wrist': sight.wrist_view(pose).shape,
              'cam_right_wrist': sight.wrist_view(pose).shape}
    observation = {'vision': {c: {'color': np.zeros((*shapes[c][:2], 3), np.uint8)} for c in CAMERAS},
                   'state': {k: np.array(pose) if k.endswith('_pose') else np.array([0.04]) for k in STATE}}
    runtime = SimpleNamespace(observation=observation, cfg={'review': {'planner_python_cell_locate': SETTINGS}})
    stub = Stub()
    result = public_locate.PublicRGBLocator(runtime, sam3=stub)({'text_prompt': 'cup', 'camera': 'cam_head',
                                                                'min_score': .2})
    assert result['found'] is True and result['camera'] == 'cam_head' and stub.calls
    assert result['protocol'] == public_locate.PROTOCOL and json.dumps(result, allow_nan=False)
    assert 'center_xyz' in json.dumps(result) or 'geometry_error' in result


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux worker rlimit implementation')
def test_worker_issues_a_locate_rpc_only_with_the_locate_method_set(tmp_path):
    cells = PlannerCells(tmp_path/'on', enabled=True, methods=LOCATE_METHODS)
    try:
        cells.submit('look', 'seen=robot.locate("cup",camera="cam_left_wrist",min_score=.4)\nresult=seen["found"]')
        request = next_message(cells)
        assert request['method'] == 'locate'
        assert request['params'] == {'text_prompt': 'cup', 'camera': 'cam_left_wrist', 'min_score': .4}
        cells.reply(request, {'found': True})
        assert next_message(cells)['value'] is True
    finally:
        cells.close()
    off = PlannerCells(tmp_path/'off', enabled=True)
    try:
        with pytest.raises(ValueError, match='locate'):
            off.submit('look', 'robot.locate("cup")')
    finally:
        off.close()


LOCATE_CELL = '''state=robot.public_state()
before=robot.locate("charger")
try:
    robot.locate("charger",camera="no_such_camera")
    bad="accepted"
except RuntimeError:
    bad="rejected"
check=''' + CHECK + '''
pose=state["current_eef"]["left"]
robot.eef_target("left",[pose["position"][0]+.002,pose["position"][1],pose["position"][2]],
    pose["quaternion_wxyz"],steps=1,gripper="keep",assessment=check)
after=robot.locate("charger",camera="cam_left_wrist",min_score=.5)
result={"before":before["found"],"after_camera":after["camera"],"bad":bad}
'''


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='actual Rust Kernel explicitly required')
async def test_actual_kernel_cell_locates_before_and_after_one_row_without_rows_or_memory(
        tmp_path, config, observation, backend, monkeypatch):
    seen = []
    def fake_locate(primitives, text_prompt, camera, min_score):
        obs = primitives.env.get_obs()
        seen.append(dict(camera=camera, colour_only=primitives.colour_only, keys=set(obs),
                         vision={k: set(v) for k, v in obs['vision'].items()}, state=set(obs['state'])))
        return {'found': True, 'camera': camera, 'centroid_rc': [1, 2]}
    class Locator(public_locate.PublicRGBLocator):
        def __init__(self, runtime):
            super().__init__(runtime, sam3=object(), locate=fake_locate)
    monkeypatch.setattr(public_locate, 'PublicRGBLocator', Locator)
    def script(number, runtime):
        if number == 1:
            return {'kind': 'python_cell', 'cell_id': 'locate-cell', 'row_budget': 1, 'code': LOCATE_CELL}
        return hold(runtime) if number == 2 else None
    h = Planner(tmp_path, config, observation, backend, monkeypatch, script, planner_python_cell_locate=SETTINGS)
    runtime = h.runtime
    try:
        await h.start()
        rows = await asyncio.wait_for(runtime.get_action(), 20)
        assert len(rows) == 1 and runtime.gate.step == 0 and len(h.primary.bodies) == 1
        await h.execute(rows)
        rows = await asyncio.wait_for(runtime.get_action(), 20)
        owner = runtime.teacher._planner_cell_owner
        assert owner.cells.records['locate-cell']['result']['value'] == {
            'before': True, 'after_camera': 'cam_left_wrist', 'bad': 'rejected'}
        assert runtime.gate.step == 1 and len(h.primary.bodies) == 2  # the eef row only
        assert [s['camera'] for s in seen] == ['cam_head', 'cam_left_wrist']
        assert all(s['colour_only'] and s['keys'] == {'vision', 'state'} and s['state'] == set(STATE)
                   and s['vision'] == {c: {'color'} for c in CAMERAS} for s in seen)
        records = runtime.teacher.context_controller.stage_records.read(kind='python_cell_locate')
        assert [('result' in r['payload'], r['payload'].get('error_type')) for r in records] == [
            (True, None), (False, 'ValueError'), (True, None)]
        assert all(r['payload']['executed_rows'] == 0 for r in records)
        await h.execute(rows)
        assert runtime.gate.step == 2 and backend.calls == 0
    finally:
        await h.close()
