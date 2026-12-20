import numpy as np
import pytest
from oeh_policy.stmem_crossview import compare_views


def fixture():
    y,x=np.mgrid[20:30,10:20];world=np.column_stack((x.ravel()/100,y.ravel()/100,np.ones(x.size)))
    t=np.eye(4);t[0,3]=.1
    mask=np.zeros((100,100),bool);mask[20:30,0:10]=True
    c={'K':[[100,0,0],[0,100,0],[0,0,1]],'world_from_camera':t.tolist(),'time':0.,
        'units':'m','convention':'opencv','rgb_shape':[100,100],'frame_id':'world'}
    local=world-[.1,0,0]
    return world,dict(global_time=0.,local_time=0.,local_calibration=c,local_mask=mask,local_points=local,identity_status='matched',global_frame_id='world')


def test_independent_view_alignment_and_raw_offset_are_measured():
    world,kw=fixture();aligned=compare_views(world,**kw)
    assert aligned['projected_mask_hit_fraction']==1.
    assert aligned['global_to_local_nearest_surface_m']['max']<1e-12
    kw['local_calibration']['world_from_camera']=np.eye(4).tolist()
    offset=compare_views(world,**kw)
    assert offset['projected_mask_hit_fraction']==0.
    assert offset['distance_to_observed_mask_pixels']['median']==5.5
    assert np.isclose(offset['global_to_local_nearest_surface_m']['median'],.055)
    assert offset['registration']=='none'


def test_crossview_refuses_missing_time_calibration_or_identity():
    world,kw=fixture()
    assert compare_views(world,**{**kw,'local_time':1.})['status']=='unavailable'
    assert compare_views(world,**{**kw,'identity_status':'unverified'})['status']=='unavailable'
    assert compare_views(world,**{**kw,'local_calibration':None})['status']=='unavailable'
    kw['local_calibration']['rgb_shape']=[50,50]
    with pytest.raises(ValueError):compare_views(world,**kw)
