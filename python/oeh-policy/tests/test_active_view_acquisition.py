"""Experimental OOV acquisition offers are bounded hypotheses, never motion."""
import copy
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from oeh_policy import active_view as view
from oeh_policy.planner import stamp
from oeh_policy.review import DEFAULT_LIMITS
from oeh_policy.teacher import runtime_prompt, runtime_tool
from test_active_view import fixture, query, plan_fixture
from test_multiview import capture
from test_review_mode import assessment


def synthetic(angle=.8):
    cap = capture()
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec([0,angle,0]).as_matrix()
    cap['views'][2]['calibration']['world_from_camera'] = T.tolist()
    state = dict(left_ee_pose=[0,0,.5,1,0,0,0],
                 right_ee_pose=[0,0,0,math.cos(angle/2),0,math.sin(angle/2),0])
    action = dict(arm='right',camera='cam_head',pixel=[28,21],depth_range_m=[.4,.6],
                  goal='coverage',max_motion_steps=5)
    bounds = {arm:[[-2,2]]*3 for arm in ('left','right')}
    return cap, state, action, bounds


def generate(angle=.8, enabled=False):
    cap,state,action,bounds = synthetic(angle)
    return view.generate(cap,state,{'left':1.,'right':1.},action,DEFAULT_LIMITS,bounds,
                         {**view.DEFAULTS,'allow_acquisition_progress':enabled})


def test_flag_is_boolean_and_off_by_default():
    cfg = dict(mode='planner',native_step_limit=50,active_view={'execution':'bounded_eef'})
    view.validate_config(cfg)
    assert cfg['active_view']['allow_acquisition_progress'] is False
    for invalid in (0,1,'false',None):
        with pytest.raises(ValueError,match='must be boolean'):
            view.validate_config({**cfg,'active_view':{**cfg['active_view'],'allow_acquisition_progress':invalid}})


def test_oov_offer_is_opt_in_and_preserves_rows_and_grips():
    assert generate(enabled=False)[0] == []
    candidates,points,_,before = generate(enabled=True)
    assert before['projected_coverage']==0 and candidates
    cap,state,action,_ = synthetic()
    for candidate in candidates:
        assert candidate['predicted']['projected_coverage']==0
        assert candidate['steps']<=5 and candidate['steps']==len(candidate['rows'])
        assert candidate['acquisition_progress']['hypotheses']==15
        assert candidate['acquisition_progress']['minimum_bearing_reduction_rad']>1e-6
        assert candidate['acquisition_progress']['minimum_frustum_gap_reduction_rad']>1e-6
        for row in candidate['rows']:
            assert np.array_equal(row['left_ee_pose'],state['left_ee_pose'])
            assert row['left_ee_joint_state']==[1.] and row['right_ee_joint_state']==[1.]
        target = candidate['target']['right']
        assert np.linalg.norm(target[:3]-state['right_ee_pose'][:3])<=.02+1e-12
        assert view.angle_between(target[3:],state['right_ee_pose'][3:])<=.2+1e-12


def test_positive_coverage_priority_and_default_fields_are_unchanged():
    old = generate(.5,False)[0]
    new = generate(.5,True)[0]
    assert old and any('acquisition_progress'in c for c in new)
    assert 'acquisition_progress' not in new[0]
    for before,after in zip(old,[c for c in new if 'acquisition_progress'not in c]):
        assert before['index']==after['index'] and view.plain(before['rows'])==view.plain(after['rows'])
        assert before['predicted']==after['predicted']


def test_all_declared_hypotheses_front_and_strict_progress_are_required():
    cap,_,_,_ = synthetic()
    camera = copy.deepcopy(cap['views'][2]['calibration'])
    rotated = copy.deepcopy(camera)
    # Construct the after transform explicitly, without a robot action.
    T=np.asarray(camera['world_from_camera']);T[:3,:3]=Rotation.from_rotvec([0,.6,0]).as_matrix()
    rotated['world_from_camera']=T.tolist()
    points=np.array([[0,0,.4],[0,0,.5],[0,0,.6]])
    assert view.acquisition_progress(points,camera,rotated) is not None
    assert view.acquisition_progress(points,camera,camera) is None
    assert view.acquisition_progress(points,rotated,camera) is None
    assert view.acquisition_progress(np.r_[points,[[0,0,-.5]]],camera,rotated) is None
    assert view.acquisition_progress(np.r_[points,[[np.nan,0,.5]]],camera,rotated) is None
    skewed=copy.deepcopy(rotated);skewed['K'][0][1]=1.
    assert view.acquisition_progress(points,camera,skewed) is None


@pytest.mark.asyncio
async def test_default_positive_reply_has_no_new_metadata(tmp_path,config,observation,backend):
    runtime,packet,reply,action=await plan_fixture(tmp_path,config,observation,backend)
    assert runtime.cfg['active_view']['allow_acquisition_progress'] is False
    assert not {'purpose','visibility','acquisition_progress','further_observation_may_be_needed'} & reply.keys()
    assert 'acquisition_progress' not in runtime.view_plans[reply['plan_id']]


async def progress_fixture(tmp_path,config,observation,backend):
    runtime,packet = fixture(tmp_path,config,observation,backend)
    runtime.cfg['active_view']['allow_acquisition_progress']=True
    cap,state,_,_ = synthetic()
    runtime.observation['state']['right_ee_pose']=state['right_ee_pose']
    runtime.stmem_camera_metadata={v['camera']:v['calibration']for v in cap['views']}
    runtime.planner_packet_stamp=stamp(runtime)
    action={**query(runtime,packet),'goal':'coverage'}
    reply=await view.query_view(runtime,action,packet,None)
    assert reply['status']=='proposed',reply
    assert reply['purpose']=='bounded_acquisition_progress' and reply['visibility']=='unknown'
    assert reply['expected']['projected_coverage']==0 and reply['executed_steps']==0
    observe=dict(request_id=packet['request_id'],mode='observe',plan_id=reply['plan_id'],steps=reply['steps'],
                 reason='Bounded acquisition; visibility is still unknown.',assessment=assessment(first=True,intent='uncertain'))
    return runtime,packet,reply,observe


@pytest.mark.asyncio
async def test_progress_reply_schema_prompt_no_motion_and_budget(tmp_path,config,observation,backend):
    runtime,packet,reply,observe=await progress_fixture(tmp_path,config,observation,backend)
    assert backend.calls==0 and runtime.gate.step==0
    prompt=runtime_prompt(runtime);schema=runtime_tool(runtime)
    runtime.cfg['active_view']['allow_acquisition_progress']=False
    assert runtime_prompt(runtime)==prompt and runtime_tool(runtime)==schema
    with pytest.raises(ValueError,match='disabled'):view.decision(runtime,observe,packet,None)
    runtime.cfg['active_view']['allow_acquisition_progress']=True
    runtime.view_motion_reserved=runtime.cfg['active_view']['episode_motion_steps']-1
    with pytest.raises(ValueError,match='budget'):view.decision(runtime,observe,packet,None)


@pytest.mark.asyncio
@pytest.mark.parametrize('change',['state','capture','serial'])
async def test_progress_cannot_bypass_existing_staleness(tmp_path,config,observation,backend,change):
    runtime,packet,reply,observe=await progress_fixture(tmp_path,config,observation,backend)
    if change=='state':runtime.observation['state']['left_ee_pose'][0]+=.01
    if change=='capture':runtime.stmem_camera_metadata['cam_head']['K'][0][0]+=1
    if change=='serial':runtime.view_motion_serial=1
    with pytest.raises(ValueError):view.decision(runtime,observe,packet,None)
    assert backend.calls==0
