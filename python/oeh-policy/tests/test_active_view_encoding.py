"""Actual encoded view commands must satisfy the unchanged observe admission."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from oeh_policy import active_view as view
from oeh_policy.review import DEFAULT_LIMITS


def assert_actual_admission(monkeypatch,rows,start,grips):
    plan=dict(action={'arm':'left'},rows=rows,steps=len(rows))
    monkeypatch.setattr(view,'check_plan',lambda runtime,ident,binding:plan)
    checked=[]
    runtime=SimpleNamespace(observation={'state':{a+'_ee_pose':start[a] for a in start}},
        method=SimpleNamespace(limits=DEFAULT_LIMITS,check_row=lambda row:checked.append(row)))
    admitted=view.admit_rows(runtime,dict(plan_id='fixed',steps=len(rows)),None)
    assert view.plain(rows)==view.plain(admitted) and len(checked)==len(rows)
    previous=start
    for row in admitted:
        previous=view._check_row_rate(previous,row,DEFAULT_LIMITS)
        assert np.array_equal(row['right_ee_pose'],start['right'])
        for arm in ('left','right'):
            assert float(row[arm+'_ee_joint_state'][0])==grips[arm]


@pytest.mark.parametrize('seed',range(24))
def test_random_encoded_boundary_rows_actual_admit(monkeypatch,seed):
    rng=np.random.default_rng(seed)
    start={a:np.r_[rng.uniform(-1.1,1.1,3),np.roll(Rotation.random(random_state=rng).as_quat(),1)].astype(np.float32)
           for a in ('left','right')}
    start={a:np.asarray(p,float) for a,p in start.items()}
    target=view.pose_matrix(start['left'])
    delta=rng.normal(size=3);delta*=.02/np.linalg.norm(delta);target[:3,3]+=delta
    rv=rng.normal(size=3);rv*=.2/np.linalg.norm(rv)
    target[:3,:3]=Rotation.from_rotvec(rv).as_matrix() @ target[:3,:3]
    grips={'left':float(np.float32(.37)),'right':.625}
    result=view._encoded_candidate(start,grips,'left',target,DEFAULT_LIMITS,
        {a:[[-2,2]]*3 for a in start},.02,.2,4)
    assert result is not None
    rows,targets,end=result
    assert 1<=len(rows)<=4
    assert np.linalg.norm(targets['left'][:3]-start['left'][:3])<=.02
    assert view.angle_between(targets['left'][3:],start['left'][3:])<=.2
    np.testing.assert_array_equal(end,view.pose_matrix(rows[-1]['left_ee_pose']))
    assert_actual_admission(monkeypatch,rows,start,grips)


def test_public_l7_previous_float32_failure_now_passes_real_admit(monkeypatch):
    root=Path(__file__).resolve().parents[3]/'experiments/research/precision-perception/runs/20261029-existing-view-native'
    sample=json.loads((root/'public-test-fixture.json').read_text())
    hypothesis=json.loads((root/'target-hypothesis.json').read_text())
    controls=json.loads((root/'controls.json').read_text())
    state={k:np.asarray(v,float) for k,v in sample['state'].items()}
    cap=dict(views=[dict(camera=v['camera'],rgb=np.zeros((*v['original_shape'],3),np.uint8),
        calibration=dict(K=v['K_original'],world_from_camera=v['world_from_camera'],rgb_shape=v['original_shape']))
        for v in sample['views']])
    action={k:hypothesis[k] for k in ('arm','camera','pixel','depth_range_m','goal','max_motion_steps')}
    grips={a:float(state[a+'_ee_joint_state'][0]) for a in ('left','right')}
    candidates,points,mount,before=view.generate(cap,state,grips,action,controls['limits'],
        {a:controls['action_limits'][a+'_xyz_bounds'] for a in grips},view.DEFAULTS)
    assert candidates and before['projected_coverage']==0
    chosen=candidates[0]
    assert chosen['predicted']['projected_coverage']>0 and chosen['steps']<=4
    assert_actual_admission(monkeypatch,chosen['rows'],{a:state[a+'_ee_pose'] for a in grips},grips)
    # Proxy recomputed from the ACTUAL encoded final EEF, not ideal matrix.
    cameras={v['camera']:v for v in cap['views']}
    actual={**cameras['cam_left_wrist']['calibration'],
        'world_from_camera':(view.pose_matrix(chosen['rows'][-1]['left_ee_pose']) @ mount).tolist()}
    assert chosen['predicted']==view.quality(points,actual,cameras['cam_head']['calibration'])


def test_scale_one_preserved_and_finite_failure_closed(monkeypatch):
    start={a:np.array([x,0.,.75,1.,0,0,0]) for a,x in (('left',-.25),('right',.25))}
    target=view.pose_matrix(start['left']);target[:3,3]+=[.005,0,0]
    grips={'left':.5,'right':1.};bounds={a:[[-2,2]]*3 for a in start}
    result=view._encoded_candidate(start,grips,'left',target,DEFAULT_LIMITS,bounds,.02,.2,4)
    assert result is not None
    original=view.track(start,[{**start,'left':view.matrix_pose(target)}],[grips],.02,.1)
    original=view._stationary_rows(original,start,'left')
    assert view.plain(result[0])==view.plain(original)
    assert_actual_admission(monkeypatch,result[0],start,grips)
    # No budget, stationary arm outside bounds, or a grip not exactly encodable
    # cannot silently acquire wider limits or a different grip command.
    assert view._encoded_candidate(start,grips,'left',target,DEFAULT_LIMITS,bounds,.02,.2,0)is None
    bad=copy.deepcopy(bounds);bad['right']=[[0,0]]*3
    assert view._encoded_candidate(start,grips,'left',target,DEFAULT_LIMITS,bad,.02,.2,4)is None
    assert view._encoded_candidate(start,{**grips,'left':.333333333333},'left',target,DEFAULT_LIMITS,bounds,.02,.2,4)is None


def test_exhaustion_preserves_strict_admission_threshold(monkeypatch):
    start={a:np.array([x,0.,.75,1.,0,0,0]) for a,x in (('left',-.25),('right',.25))}
    target=view.pose_matrix(start['left']);target[0,3]+=.02
    calls=[]
    def invalid(*args):
        calls.append(1)
        row={a+'_ee_pose':p.copy() for a,p in start.items()}
        row.update(left_ee_joint_state=[1.],right_ee_joint_state=[1.])
        row['left_ee_pose'][0]+=.02000001
        return [row]
    monkeypatch.setattr(view,'track',invalid)
    assert view._encoded_candidate(start,{'left':1.,'right':1.},'left',target,DEFAULT_LIMITS,
        {a:[[-2,2]]*3 for a in start},.02,.2,4)is None
    assert len(calls)==5


def test_nonzero_float32_grip_commands_preserve_original_bits(monkeypatch):
    start={a:np.array([x,0.,.75,1.,0,0,0]) for a,x in (('left',-.25),('right',.25))}
    target=view.pose_matrix(start['left']);target[0,3]+=.005
    raw={'left':np.array([.1234567],np.float32),'right':np.array([.800013],np.float32)}
    grips={a:float(v[0]) for a,v in raw.items()}
    result=view._encoded_candidate(start,grips,'left',target,DEFAULT_LIMITS,
        {a:[[-2,2]]*3 for a in start},.02,.2,4)
    assert result is not None
    for row in result[0]:
        for a in raw:
            assert row[a+'_ee_joint_state'].dtype==raw[a].dtype
            assert row[a+'_ee_joint_state'].tobytes()==raw[a].tobytes()
    assert_actual_admission(monkeypatch,result[0],start,grips)
