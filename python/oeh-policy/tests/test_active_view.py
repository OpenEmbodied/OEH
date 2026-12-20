"""Observation planning is not motion, and motion is not accuracy evidence."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from jsonschema import validate

from oeh_policy import active_view as view
from oeh_policy.review import intent_from_decision
from oeh_policy.teacher import runtime_tool, runtime_prompt
from test_planner_mode import setup, envelope
from test_review_mode import assessment
from test_multiview import capture


def fixture(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime.cfg['active_view'] = {'execution':'bounded_eef'}
    view.validate_config(runtime.cfg)
    runtime._packet_sim_time = lambda: .1
    cap = capture()
    runtime.observation['vision'] = {v['camera']:{'color':v['rgb']} for v in cap['views']}
    runtime.stmem_camera_metadata = {v['camera']:v['calibration'] for v in cap['views']}
    runtime.method.gripper_commands['right']=1.
    return runtime, packet


def query(runtime, packet):
    return dict(kind='query_view',request_id=packet['request_id'],observation_id=runtime.observation_id,
                query_id='v1',arm='right',camera='cam_head',pixel=[28,21],depth_range_m=[.4,.6],
                goal='parallax',max_motion_steps=5,free_arm_evidence='Current images show no held object or contact.',
                reason='Resolve depth with a better second view.')


async def plan_fixture(tmp_path, config, observation, backend):
    runtime, packet=fixture(tmp_path,config,observation,backend)
    reply=await view.query_view(runtime,query(runtime,packet),packet,None)
    assert reply['status']=='proposed', reply
    action=dict(request_id=packet['request_id'],mode='observe',plan_id=reply['plan_id'],steps=reply['steps'],
                reason='Observe before approaching.',assessment=assessment(first=True,intent='uncertain'))
    return runtime, packet, reply, action


@pytest.mark.asyncio
async def test_query_schema_no_motion_and_exact_grip_and_other_arm(tmp_path,config,observation,backend):
    runtime,packet,reply,action=await plan_fixture(tmp_path,config,observation,backend)
    schema=runtime_tool(runtime)['parameters']
    for a in (query(runtime,packet),action):
        validate({k:v for k,v in envelope(a).items() if k in schema['properties']},schema)
    assert backend.calls==0 and runtime.gate.step==0
    decision=view.decision(runtime,action,packet,None)
    intent=intent_from_decision(decision,packet['observation_id'],packet['candidate_id'])
    runtime.method.check_intent(intent)
    rows=view.admit_rows(runtime,intent,None)
    assert 1<=len(rows)<=5
    for row in rows:
        assert np.array_equal(row['left_ee_pose'],runtime.observation['state']['left_ee_pose'])
        assert row['left_ee_joint_state'][0]==runtime.method.gripper_commands['left']
        assert row['right_ee_joint_state'][0]==1.
    assert reply['expected']['scope'].endswith('not_visibility_or_accuracy')
    view.offered(runtime,intent,rows)
    with pytest.raises(ValueError,match='consumed'):
        view.admit_rows(runtime,intent,None)
    assert runtime.view_motion_reserved==len(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize('change',['pose','grip','pixels','calibration','motion','budget','binding'])
async def test_admission_rechecks_current_conditions(tmp_path,config,observation,backend,change):
    runtime,packet,reply,action=await plan_fixture(tmp_path,config,observation,backend)
    if change=='pose': runtime.observation['state']['left_ee_pose'][0]+=.01
    if change=='grip': runtime.method.gripper_commands['left']=.4
    if change=='pixels': runtime.observation['vision']['cam_head']['color'][:]=255
    if change=='calibration': runtime.stmem_camera_metadata['cam_head']['K'][0][0]+=1
    if change=='motion': runtime.view_motion_serial=1
    if change=='budget': runtime.gate.step=runtime.cfg['native_step_limit']
    if change=='binding': runtime.view_plans[reply['plan_id']]['binding']={'node_id':'other','revision':2}
    with pytest.raises(ValueError): view.decision(runtime,action,packet,None)


@pytest.mark.asyncio
async def test_identical_holds_revalidate_no_requery_and_receipt_not_accuracy(tmp_path,config,observation,backend):
    runtime,packet,reply,action=await plan_fixture(tmp_path,config,observation,backend)
    for meta in runtime.stmem_camera_metadata.values(): meta['capture_sequence']+=1
    runtime.gate.step+=1
    rows=view.admit_rows(runtime,action,None)
    view.offered(runtime,action,rows)
    runtime.observation['state']=copy.deepcopy(rows[-1])
    view.receipt(runtime,action,{'executed_steps':len(rows)})
    result=view.observation_result(runtime)
    assert result['execution']=='executed' and result['observation']=='insufficient_evidence'
    assert result['accuracy_improvement'] is None
    assert view.observation_result(runtime) is None
    assert runtime.view_motion_reserved==len(rows)


@pytest.mark.asyncio
async def test_query_idempotence_failure_budget_and_opt_in(tmp_path,config,observation,backend):
    runtime,packet=fixture(tmp_path,config,observation,backend)
    action=query(runtime,packet)
    first=await view.query_view(runtime,action,packet,None)
    assert await view.query_view(runtime,action,packet,None)==first
    with pytest.raises(ValueError,match='reused'): await view.query_view(runtime,{**action,'reason':'changed'},packet,None)
    runtime.method.gripper_commands['right']=.5
    failure=await view.query_view(runtime,{**action,'query_id':'v2'},packet,None)
    assert failure['status']=='unavailable' and failure['executed_steps']==0
    assert 'query_view' in json.dumps(runtime_tool(runtime))
    assert 'not whole-arm collision/IK certification' in runtime_prompt(runtime)
    runtime.cfg.pop('active_view')
    assert 'query_view' not in json.dumps(runtime_tool(runtime))
    assert 'query_view' not in runtime_prompt(runtime)
    with pytest.raises(ValueError,match='disabled'): await view.query_view(runtime,action,packet,None)


def test_config_rejects_silent_enable_and_limit_bypass():
    for value in ({}, {'execution':'certified'}, {'execution':'bounded_eef','rotation_rad':2},
                  {'execution':'bounded_eef','state_tolerance_m':.1}):
        with pytest.raises(ValueError): view.validate_config({'mode':'planner','native_step_limit':50,'active_view':value})


@pytest.mark.parametrize('pixels,depths', [([0,0],[.3,.6]),([28,21],[.6,.3]),([28,21],[np.nan,.6])])
def test_chart_invalid_inputs(pixels,depths):
    with pytest.raises(ValueError): view.chart_points(capture()['views'][0],pixels,depths)


@pytest.mark.asyncio
async def test_observe_keeps_cumulative_guard_and_partial_budget(tmp_path,config,observation,backend):
    from oeh_policy.runtime import Runtime
    from test_review_guard import guard, packet as guard_packet, record, zturn
    runtime,packet,reply,action=await plan_fixture(tmp_path,config,observation,backend)
    runtime.guard=guard()
    p=guard_packet(0)
    runtime.guard.at_packet(p)
    plan=runtime.view_plans[reply['plan_id']]
    # A geometrically proposed endpoint is still subject to cumulative rotation.
    plan['target']['left'][3:]=zturn(130)
    refusal=Runtime.review_guard_refusal(runtime,p,action,action['assessment'])
    assert 'wrist_turn' in refusal
    runtime.guard.at_packet(guard_packet(1,previous=record(0,'observe',1)))
    assert runtime.guard.stretch==1
    rows=copy.deepcopy(plan['rows'])
    view.offered(runtime,action,rows)
    view.receipt(runtime,action,{'executed_steps':0})
    assert runtime.view_motion_reserved==0 and plan['status']=='partial'
    with pytest.raises(ValueError,match='consumed'):
        view.admit_rows(runtime,action,None)
