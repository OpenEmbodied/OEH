import numpy as np
from types import SimpleNamespace
from oeh_eval.camera_calibration import camera_metadata, instrument, instrument_capture
import pytest


def params(camera, shape, fx=320., fy=480.):
    h,w=shape[:2]
    xyz,_=camera.get_world_pose(camera_axes='usd')
    world=np.eye(4); world[:3,3]=xyz
    return dict(cameraModel='pinhole',metersPerSceneUnit=1.,renderProductResolution=[w,h],
        cameraProjection=[[2*fx/w,0,0,0],[0,2*fy/h,0,0],[0,0,-1.002,-1],[0,0,-.2002,0]],
        cameraViewTransform=np.linalg.inv(world).T.ravel().tolist())


def capture_for(cameras, shape):
    return SimpleNamespace(num_envs=1,_oeh_render_camera_params=[
        dict(path=f'/actual/rgb/{i}',annotator=SimpleNamespace(get_data=lambda c=c:params(c,shape)))
        for i,c in enumerate(cameras)])


def test_optical_axes_and_anisotropic_intrinsics():
    camera=SimpleNamespace(get_world_pose=lambda **kw:([2,3,4],[1,0,0,0]),
        get_focal_length=lambda:10,get_horizontal_aperture=lambda:20,get_vertical_aperture=lambda:10)
    meta=camera_metadata(camera,[1,1,1],(480,640,3), renderer_params=params(camera,(480,640,3)), render_product="/actual/rgb")
    assert np.allclose(meta['K'],[[320,0,320],[0,480,240],[0,0,1]])
    assert np.allclose(np.array(meta['world_from_camera'])[:3,3],[1,2,3])
    assert np.allclose(np.array(meta['world_from_camera'])[:3,:3],np.diag([1,-1,-1]))
    assert meta['same_observation'] is True


def test_hook_adds_camera_only_metadata(tmp_path):
    camera=SimpleNamespace(get_world_pose=lambda **kw:([0,0,1],[1,0,0,0]),
        get_focal_length=lambda:10,get_horizontal_aperture=lambda:20,get_vertical_aperture=lambda:10)
    class Obs:
        capture_manager=capture_for([camera],(4,6,3))
        camera_manager=SimpleNamespace(camera_names=[['cam_head']],cameras=[[camera]],
            sim=SimpleNamespace(scene=SimpleNamespace(env_origins=[[0,0,0]])))
        def get_obs(self):return {0:{'vision':{'cam_head':{'color':np.zeros((4,6,3))}}}}
    instrument(Obs,tmp_path)
    result=Obs().get_obs()[0]['vision']['cam_head']
    assert set(result)=={'color','stmem_calibration'}
    assert list(tmp_path.glob('camera-calibration-*.json'))


def test_hook_records_moving_wrists_at_each_observation(tmp_path):
    import json
    position=[0.,0.,1.]
    def camera(pos):
        return SimpleNamespace(get_world_pose=lambda **kw:(list(pos),[1,0,0,0]),get_focal_length=lambda:10,
            get_horizontal_aperture=lambda:20,get_vertical_aperture=lambda:10)
    names=['cam_head','cam_left_wrist','cam_right_wrist']
    cameras=[camera([0,0,2]),camera(position),camera([1,0,1])]
    class Obs:
        capture_manager=capture_for(cameras,(4,6,3))
        camera_manager=SimpleNamespace(camera_names=[names],cameras=[cameras],
            sim=SimpleNamespace(scene=SimpleNamespace(env_origins=[[0,0,0]])))
        def get_obs(self):return {0:{'vision':{c:{'color':np.zeros((4,6,3))} for c in names}}}
    instrument(Obs,tmp_path);obj=Obs();first=obj.get_obs();position[0]=.25;second=obj.get_obs()
    assert set(json.loads(next(tmp_path.glob('*.json')).read_text()))==set(names)
    rows=[json.loads(s) for s in next(tmp_path.glob('*.jsonl')).read_text().splitlines()]
    assert len(rows)==2 and rows[1]['observation_sequence']==2
    assert rows[0]['cameras']['cam_left_wrist']['world_from_camera'][0][3]==0.
    assert rows[1]['cameras']['cam_left_wrist']['world_from_camera'][0][3]==.25
    assert second[0]['vision']['cam_left_wrist']['stmem_calibration']['same_observation'] is True


@pytest.mark.parametrize('change', ['missing','model','units','pose','resolution'])
def test_rejects_unknown_or_mismatched_render_metadata(change):
    camera=SimpleNamespace(get_world_pose=lambda **kw:([0,0,1],[1,0,0,0]))
    meta=params(camera,(480,640,3))
    if change=='missing': meta=None
    elif change=='model':meta['cameraModel']='unknown'
    elif change=='units':meta['metersPerSceneUnit']=.01
    elif change=='pose':meta['cameraViewTransform'][12]=.5
    else:meta['renderProductResolution']=[480,640]
    with pytest.raises(ValueError):
        camera_metadata(camera,[0,0,0],(480,640,3),renderer_params=meta,render_product='/actual/rgb')


def test_capture_hook_attaches_to_existing_products_once_without_render_or_step():
    events=[]; annotations=[]
    class Capture:
        num_envs=1; camera_names=[['head','left','right']]
        def init_cameras(self):
            events.append('original');self.tiled_render_products=[SimpleNamespace(path=f'/rgb/{i}') for i in range(3)]
            return 42
    def factory():
        anno=SimpleNamespace(attach=lambda path: events.append(path))
        annotations.append(anno);return anno
    instrument_capture(Capture,factory);instrument_capture(Capture,factory)
    obj=Capture();assert obj.init_cameras()==42
    assert events==['original','/rgb/0','/rgb/1','/rgb/2']
    assert [r['annotator'] for r in obj._oeh_render_camera_params]==annotations


def test_observation_without_prior_camera_params_is_rejected():
    class Obs:
        camera_manager=SimpleNamespace()
        def get_obs(self):return {0:{'vision':{}}}
    instrument(Obs,None)
    with pytest.raises(RuntimeError,match='not attached before capture'):
        Obs().get_obs()


def test_actual_head_projection_overrides_nominal_aperture_and_records_provenance():
    camera=SimpleNamespace(get_world_pose=lambda **kw:([0,0,1],[1,0,0,0]),
        get_focal_length=lambda:100.,get_horizontal_aperture=lambda:222.12,get_vertical_aperture=lambda:142.66)
    data=params(camera,(480,640,3));data['cameraProjection']=[.900414194857492,0,0,0,0,1.2005522598099891,0,0,0,0,.0005002501,-1,0,0,.005002501,0]
    out=camera_metadata(camera,[0,0,0],(480,640,3),renderer_params=data,render_product='/actual/tiled/head')
    assert np.allclose(np.diag(out['K'])[:2],[288.1325423543974]*2)
    assert out['calibration_revision']=='native-render-product-pinhole-v2'
    assert out['render_product']=='/actual/tiled/head'
    assert out['source']=='native_rgb_render_product_projection_and_camera_pose'


def test_policy_boundary_preserves_new_k_but_drops_dense_projection_provenance():
    from oeh_policy.perception.stmem_calibration import project_calibration
    camera=SimpleNamespace(get_world_pose=lambda **kw:([0,0,1],[1,0,0,0]))
    color=np.zeros((48,64,3),dtype=np.uint8)
    meta=camera_metadata(camera,[0,0,0],color.shape,
        renderer_params=params(camera,color.shape),render_product='/actual/tiled/head')
    projected=project_calibration({'color':color,'stmem_calibration':meta})
    assert projected['K']==meta['K']
    assert projected['calibration_revision']=='native-render-product-pinhole-v2'
    assert not any(k in projected for k in ['render_product','render_projection','render_view_transform','source'])
