"""Campaign configuration, real packet construction and submitted reset context."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from oeh_policy.task_specs import PRESS_TASK_SPEC, prepare_public_task_protocol, validate_prepared_task_protocol


def test_missing_spec_is_rejected_and_other_tasks_do_not_inherit_it():
    cfg={'review':{'task':'press_by_number'},'stmem':{}}
    with pytest.raises(ValueError):validate_prepared_task_protocol(cfg,'press_by_number')
    prepare_public_task_protocol(cfg,'press_by_number')
    assert validate_prepared_task_protocol(cfg,'press_by_number')==PRESS_TASK_SPEC['id']
    cfg['review']['task']='insert_tubes'
    with pytest.raises(ValueError):validate_prepared_task_protocol(cfg,'insert_tubes')
    prepare_public_task_protocol(cfg,'insert_tubes')
    assert validate_prepared_task_protocol(cfg,'insert_tubes') is None


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['review-stmem','planner'])
async def test_actual_first_packet_contains_public_spec(config,backend,observation,tmp_path,mode):
    from oeh_policy.runtime import Runtime
    from oeh_policy.contracts import validate_config
    from oeh_policy.robodojo_clock import RoboDojoClock
    template=json.loads((Path(__file__).parents[1]/'examples/openwam-review-stmem.template.json').read_text())
    calibration=tmp_path/'calibration.json';calibration.write_text(json.dumps({'cam_head':{
        'K':[[100,0,8],[0,100,6],[0,0,1]],'world_from_camera':[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
        'frame_id':'world','convention':'opencv','units':'m'}}))
    kernel=tmp_path/'kernel';kernel.write_text('fixture')
    config.update(mode=mode,review=template['review'],stmem=template['stmem'],kernel=str(kernel))
    config['review']['task']='press_by_number';config['stmem']['calibration_file']=str(calibration)
    prepare_public_task_protocol(config,'press_by_number')
    runtime=Runtime(validate_config(config),backend)
    runtime.client=SimpleNamespace(call=AsyncMock())
    runtime.stmem.observe=AsyncMock(return_value={'entities':[]})
    observation['simulation_clock']=RoboDojoClock(SimpleNamespace(sim=SimpleNamespace(_sim_step_counter=0,physics_dt=.004))).sample()
    await runtime.update_obs(observation)
    runtime.review.candidate=[runtime.observation['state']]
    runtime.review.candidate_id='candidate';runtime.review.observation_id='image-0'
    await runtime._review_wake('first',None)
    assert runtime.review.packet['task_spec']==PRESS_TASK_SPEC
    assert 'SECRET' not in json.dumps(runtime.review.packet)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['review-stmem','planner'])
@pytest.mark.parametrize('bounded,budget',[(False,False),(True,False),(False,True)])
async def test_actual_model_body_and_new_thread_restore_complete_spec(tmp_path,mode,bounded,budget):
    from test_task_tree_runtime import make_runtime,packet,seed_scene,ensure_tree,RecordingClient
    from test_stage_reset_policy import ready,control
    from oeh_policy.teacher import TeacherBrain
    runtime=make_runtime(tmp_path,api='codex_app_server',bounded=bounded,budget=budget)
    runtime.cfg['mode']=mode;runtime.cfg['review']['task']='press_by_number'
    runtime.gate=SimpleNamespace(step=0);runtime.planner_packet_stamp=(0,0)
    prepare_public_task_protocol(runtime.cfg,'press_by_number')
    runtime.cfg['review']['teacher'].update(max_attempts=1,context_policy={'policy':'reset-policy','input_limit':50000,'soft_ratio':.01})
    p=packet();p['task_spec']=copy.deepcopy(PRESS_TASK_SPEC);p['decision']=0
    p,_=seed_scene(runtime,p,count=3);ensure_tree(runtime,p)
    client=RecordingClient([{'codex':{'thread_id':'old'}},
        {'codex':{'thread_id':'old'},'output':[{'type':'function_call','name':'robodojo_execute','call_id':'call-2','arguments':json.dumps(control(p))}]},
        {'codex':{'thread_id':'new'}}]);client.reset_context=Mock()
    brain=TeacherBrain(runtime,client=client);c,cid=await ready(brain,p)
    await c.dispatch_actions(brain,control(p),p,cid,{'count':0},4)
    await brain._call(p)
    assert c.thread_id=='new'
    for body in [client.bodies[0],client.bodies[-1]]:
        text=json.dumps(body)
        for value in PRESS_TASK_SPEC.values():assert value in text
    assert client.reset_context.call_count==1
