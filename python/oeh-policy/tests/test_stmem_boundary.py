"""Regression for both RGB-only boundaries that dropped live camera calibration."""
import asyncio
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_eval.camera_calibration import instrument
from oeh_eval.direct_bridge import BridgeLog, ModelClientProxy
from oeh_policy.contracts import project_observation
from oeh_policy.deploy import NativeGateway
from oeh_policy.runtime import Runtime
from oeh_policy.stmem_calibration import project_calibration
from oeh_policy.stmem_runtime import SpatialWorkerClient


@pytest.mark.parametrize('wire', [False, True])
def test_live_camera_through_gateway_bridge_wire_runtime_worker(tmp_path, observation, wire):
    if wire:
        # Optional integration against the deployed, pinned XPolicyLab codec (no simulator/GPU).
        if not os.environ.get('OEH_XPL_WIRE_TEST'):
            pytest.skip('set OEH_XPL_WIRE_TEST=1 and put pinned XPolicyLab on PYTHONPATH')
        from client_server.ws.protocol.codec import encode_frame, decode_envelope
        from client_server.ws.protocol.schemas import Frame
    position = [2., 3., 4.]
    camera = SimpleNamespace(get_world_pose=lambda **kw: (position,[1,0,0,0]),
        get_focal_length=lambda: 10, get_horizontal_aperture=lambda: 20,
        get_vertical_aperture=lambda: 10)
    def renderer_params():
        view=np.eye(4);view[3,:3]=-np.array(position)
        return dict(cameraModel='pinhole',metersPerSceneUnit=1.,renderProductResolution=[16,12],
            cameraProjection=[[1,0,0,0],[0,2,0,0],[0,0,.0005,-1],[0,0,.005,0]],
            cameraViewTransform=view.ravel().tolist())
    class Obs:
        capture_manager=SimpleNamespace(num_envs=1,_oeh_render_camera_params=[
            dict(path=f'/actual/tiled/{i}',annotator=SimpleNamespace(get_data=renderer_params)) for i in range(3)])
        camera_manager = SimpleNamespace(camera_names=[['cam_head','cam_left_wrist','cam_right_wrist']], cameras=[[camera,camera,camera]],
            sim=SimpleNamespace(scene=SimpleNamespace(env_origins=[[1,1,1]])))
        def get_obs(self): return {0: copy.deepcopy(observation)}
    instrument(Obs, tmp_path/'camera')
    env = SimpleNamespace(get_obs=lambda: Obs().get_obs()[0], sim=SimpleNamespace(_sim_step_counter=500, physics_dt=.004))
    events, backend = [], []
    cfg = {'review':{'control_hz':25},'stmem': {'camera':'cam_head','perception_seconds':20,
        'calibration_file':str(tmp_path/'calibration.json')}}
    Path(cfg['stmem']['calibration_file']).write_text(json.dumps({'cam_head':{
        'source':'observation','frame_id':'env_relative_world','convention':'opencv','units':'m'}}))
    runtime = SimpleNamespace(cfg=cfg, output=tmp_path/'runtime', gate=SimpleNamespace(stopped=False,step=0), replay=None,
        contract=SimpleNamespace(project_observation=project_observation,
            model_observation=lambda runtime,obs: obs, ledger_payload=lambda runtime,obs: None,benchmark='robodojo'),
        method=SimpleNamespace(seed=lambda state: None),backend=SimpleNamespace(update_obs=backend.append),
        emit=lambda kind,payload: events.append((kind,payload)))
    runtime.episode_id='clock-boundary'
    runtime.update_simulation_clock=lambda value:Runtime.update_simulation_clock(runtime,value)
    runtime._packet_sim_time=lambda:Runtime._packet_sim_time(runtime)
    runtime.output.mkdir()
    runtime.stmem = SpatialWorkerClient(runtime)
    runtime._student_subgoal_input = lambda value: Runtime._student_subgoal_input(runtime, value)
    sample_index = -1
    async def request(payload, timeout):
        nonlocal sample_index
        sample_index += 1  # Match the actual perception worker's per-request cadence.
        with np.load(payload['input']) as data:
            assert np.allclose(data['world_from_camera'][:3,3], np.array(position)-1)
            assert np.allclose(data['K'], [[8,0,8],[0,12,6],[0,0,1]])
            assert data['rgb'].shape == (12,16,3)
        return {'schema':'oeh.perception.observation_batch.v1', 'status':'cached', 'time':payload['time'], 'sample_index':sample_index, 'duration_s':.01, 'observations':[]}
    runtime.stmem.request = request
    class Client:
        def call(self, func_name, obs):
            if wire:
                obs = decode_envelope(encode_frame(Frame(message_type='call', request_id='calibration-test',
                    evaluation_id='calibration-boundary-test',
                    payload={'func_name':'update_obs','obs':obs}))).payload['obs']
            asyncio.run(Runtime.update_obs(runtime, obs))
    log = BridgeLog(tmp_path/'events.jsonl', stmem_calibration=True)
    proxy = ModelClientProxy(Client(), log)
    gateway = NativeGateway(env, proxy, log, stmem_calibration=True)
    try:
        native = gateway.get_obs()
        native['vision']['cam_head']['stmem_calibration']['oracle'] = 'SECRET'
        proxy.call(func_name='update_obs', obs=native)
        assert 'SECRET' not in json.dumps(runtime.stmem_camera_metadata)
        assert all(set(v)=={'color'} for v in backend[-1]['vision'].values())
        assert 'simulation_clock' not in backend[-1]
        assert set(runtime.stmem_camera_metadata)=={'cam_head','cam_left_wrist','cam_right_wrist'}
        frame=runtime.stmem.scene_frames.frames[-1]
        assert all(frame['cameras'][c]['calibration'] is not None for c in frame['cameras'])
        assert asyncio.run(runtime.stmem.observe(0))['entities'] == []
        assert events[-1][0] == 'stmem_observation'
        # A moved camera must replace the prior transform through the entire chain.
        position[0] += .25
        env.sim._sim_step_counter += 1
        native = gateway.get_obs()
        proxy.call(func_name='update_obs', obs=native)
        assert runtime.memory_clock.now == .004
        assert runtime.stmem.scene_frames.frames[-1]['sim_time'] == .004
        assert runtime.stmem_camera_metadata['cam_head']['world_from_camera'][0][3] == 1.25
        # Missing calibration on the next frame must fail before WAM and erase old geometry.
        del native['vision']['cam_head']['stmem_calibration']
        with pytest.raises(ValueError, match='calibration'):
            asyncio.run(Runtime.update_obs(runtime, native))
        assert runtime.stmem_camera_metadata == {}
        assert len(backend) == 2
    finally:
        log.writers.shutdown()


def test_baseline_still_strips_calibration(tmp_path, observation):
    observation['vision']['cam_head']['stmem_calibration'] = {'oracle':'SECRET'}
    gateway = NativeGateway(SimpleNamespace(get_obs=lambda: observation), None, None)
    projected = gateway.get_obs()
    assert set(projected['vision']['cam_head']) == {'color'}
    log = BridgeLog(tmp_path/'events.jsonl')
    try:
        # The second boundary independently retains the baseline RGB-only contract.
        projected['vision']['cam_head']['stmem_calibration'] = {'oracle':'SECRET'}
        assert set(log.observation(projected)['vision']['cam_head']) == {'color'}
    finally:
        log.writers.shutdown()


@pytest.mark.parametrize('change', [
    {'same_observation':False}, {'rgb_shape':[13,16]}, {'units':'mm'},
    {'K':[[float('nan'),0,8],[0,12,6],[0,0,1]]},
    {'world_from_camera':np.zeros((4,4)).tolist()},
])
def test_invalid_camera_metadata_rejected(change):
    meta={'same_observation':True,'rgb_shape':[12,16],'units':'m','convention':'opencv',
          'frame_id':'env_relative_world','K':[[8,0,8],[0,12,6],[0,0,1]],
          'world_from_camera':np.eye(4).tolist(),**change}
    with pytest.raises(ValueError):
        project_calibration({'color':np.zeros((12,16,3)), 'stmem_calibration':meta})
