"""Primary inline IR: production compile/binding/actual Kernel integration.

Controlled numeric/teacher/Native-observation fixtures, never GPU/API or task GT.
Coder's older runtime is deliberately not wholesale replaced by this candidate.
"""
import asyncio
import copy
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock,Mock

import numpy as np
import pytest
from jsonschema import validate

pytest.importorskip('oeh_policy.planner',reason='reviewed Main planner overlay required')
from oeh_policy import planner_code as code
from oeh_policy.contracts import plain
from oeh_policy.review import ReviewMethod,angle_between


def fixture(*,even=False,hold=True,cap=4):
    cfg={'mode':'planner','review':{'planner_code':True,'limits':{'correction_max_steps':cap},
        'guard':{'even_eef':even,'hold_grip':hold}},'action_limits':{
        'frame':'env_relative_world','quaternion':'wxyz',
        'left_xyz_bounds':[[-1,1]]*3,'right_xyz_bounds':[[-1,1]]*3}}
    state={a+'_ee_pose':np.asarray([.2,.1 if a=='left' else -.1,.5,1,0,0,0],np.float32) for a in ('left','right')}
    state.update(left_ee_joint_state=np.asarray([.37],np.float32),right_ee_joint_state=np.asarray([.91],np.float32))
    method=ReviewMethod(cfg);method.seed(state)
    return cfg,state,method


def command(x=.21,z=.5,steps=1,grip='keep',arm='left'):
    return {'kind':'eef_target','arm':arm,'steps':steps,'target':{
        'position':[x,.1 if arm=='left' else -.1,z],'quaternion_wxyz':[1,0,0,0],'gripper':grip}}


def program(*commands,arms=None):
    return {'schema':code.IR_SCHEMA,'allowed_arms':arms or ['left'],'commands':list(commands or [command()]),
        'evidence_refs':[],'assumptions':['Synthetic public-pose test; no contact or task success inference.']}


@pytest.mark.parametrize('even',[False,True])
def test_code_is_real_multi_target_and_exact_fractional_keep(even):
    cfg,state,method=fixture(even=even)
    p=program(command(x=.21),command(x=.20,z=.51),command(x=.22,z=.51),command(x=.21,z=.5))
    before=copy.deepcopy(method.gripper_commands)
    rows,report=code.compile_program(p,4,method,state)
    assert len(rows)==4 and len(report['segments'])==4
    assert rows[0]['left_ee_pose'][0]==pytest.approx(.21)
    assert rows[1]['left_ee_pose'][0]==pytest.approx(.20)
    assert rows[2]['left_ee_pose'][0]==pytest.approx(.22)
    assert rows[3]['left_ee_pose'][0]==pytest.approx(.21)
    for row in rows:
        np.testing.assert_array_equal(row['right_ee_pose'],state['right_ee_pose'])
        np.testing.assert_array_equal(row['right_ee_joint_state'],state['right_ee_joint_state'])
        np.testing.assert_array_equal(row['left_ee_joint_state'],state['left_ee_joint_state'])
    assert method.gripper_commands==before
    assert 'not_physical' in report['scope']


@pytest.mark.parametrize('even',[False,True])
def test_single_segment_matches_eef_when_grip_contract_is_same(even):
    cfg,state,method=fixture(even=even)
    state['right_ee_joint_state'][:]=1.;method.gripper_commands['right']=1.
    p=program(command(x=.215,steps=2,grip='closed'))
    actual,_=code.compile_program(p,2,method,state)
    target={a:{'position':plain(state[a+'_ee_pose'][:3]),'quaternion_wxyz':[1,0,0,0],
               'gripper_closed':a=='left'} for a in ('left','right')}
    target['left']['position'][0]=.215
    old=method.rows(dict(observation_id='o',candidate_id='c',mode='eef',steps=2,reason='semantic parity',target=target),[],state)
    for one,two in zip(actual,old):
        for key in one:assert np.asarray(one[key]).tobytes()==np.asarray(two[key]).tobytes()


def test_float32_boundary_uses_original_rate_checks_and_same_row_budget():
    cfg,state,method=fixture()
    rows,report=code.compile_program(program(command(x=float(state['left_ee_pose'][0])+.02)),1,method,state)
    delta=np.linalg.norm(rows[0]['left_ee_pose'][:3]-state['left_ee_pose'][:3])
    assert delta<=method.limits['row_max_translation_m']+1e-9
    assert len(rows)==1 and report['encoding_rate_scale']<=1


def test_idle_nontrivial_quaternion_is_byte_exact_and_closed_differs_from_keep():
    cfg,state,method=fixture(hold=False)
    state['right_ee_pose'][3:]=np.asarray([.9238795,0,0,.38268343],np.float32)
    before=state['right_ee_pose'].tobytes()
    rows,_=code.compile_program(program(command(grip='closed'),command(grip='open')),2,method,state)
    assert rows[0]['left_ee_joint_state'][0]==0 and rows[1]['left_ee_joint_state'][0]==1
    assert all(row['right_ee_pose'].tobytes()==before for row in rows)


@pytest.mark.parametrize('bad',[program(command(x=.26)),program(command(steps=3),command(steps=3)),
    program(command(steps=True)),program(command(),arms=['left','left']),
    {'schema':code.IR_SCHEMA,'python':'__import__("os").system("anything")'},
    program({'kind':'call','arm':'left','steps':1,'target':command()['target']}),
    program(command(x=float('nan')))])
def test_invalid_or_over_budget_program_never_compiles(bad):
    cfg,state,method=fixture()
    with pytest.raises(ValueError):code.compile_program(bad,1,method,state)


def test_no_renewed_envelope_per_segment_and_no_silent_other_arm_recovery():
    cfg,state,method=fixture()
    with pytest.raises(ValueError,match='INITIAL'):
        code.compile_program(program(command(x=.24,steps=2),command(x=.28,steps=2)),4,method,state)
    state['right_ee_pose'][0]=1.1
    with pytest.raises(ValueError,match='silently'):
        code.compile_program(program(command()),1,method,state)


def test_compile_never_acknowledges_or_mutates_method():
    cfg,state,method=fixture();before=copy.deepcopy(method.gripper_commands)
    method.acknowledged=Mock(side_effect=AssertionError('compiler cannot acknowledge motion'))
    method.clip={'previous':'keep untouched during pure compile'}
    code.compile_program(program(command()),1,method,state)
    assert method.clip=={'previous':'keep untouched during pure compile'}
    assert method.gripper_commands==before and not method.acknowledged.called


def bound_runtime(tmp_path,config,observation,backend):
    from test_planner_mode import setup
    from test_task_tree_runtime import seed_scene,ensure_tree,mutation
    from test_task_tree import prepare
    runtime,packet=setup(tmp_path,config,observation,backend,tree=True)
    runtime.cfg['review']['planner_code']=True
    runtime.method=ReviewMethod(runtime.cfg);runtime.method.seed(runtime.observation['state'])
    packet,_=seed_scene(runtime,packet,count=3)
    runtime.review.packet=packet
    runtime.stmem.latest_scene={'frame_id':packet['scene_frame']['frame_id'],'sim_time':packet['sim_time_s']}
    runtime.planner_observation_ready=asyncio.Event();runtime.planner_observation_ready.set()
    runtime.planner_observation_error=False;runtime.observed_step=0
    runtime.teacher=SimpleNamespace(context_controller=SimpleNamespace(generation=0))
    tree=ensure_tree(runtime,packet)
    from oeh_policy.memory.task_tree_runtime import source
    tree.update(mutation([prepare()]),source=source(packet,'prepare'))
    binding={'node_id':tree.current_id,'revision':tree.revision}
    return runtime,packet,binding


def action(packet,steps=2,p=None):
    from test_review_mode import assessment
    return {'request_id':packet['request_id'],'mode':'code','steps':steps,'reason':'Execute the explicitly planned bounded sequence.',
        'candidate_id':None,'assessment':assessment(first=True),
        'program':p or program(command(x=.205),command(x=.21))}


def test_inline_artifact_freezes_source_and_actual_admission_recompiles(tmp_path,config,observation,backend):
    runtime,packet,binding=bound_runtime(tmp_path,config,observation,backend)
    response=action(packet)
    decision=code.decision(runtime,response,packet,binding)
    response['program']['commands'][0]['target']['position'][0]=999
    artifact=decision['code_artifact'];payload=code.validate_artifact(artifact)
    params={'observation_id':packet['observation_id'],'candidate_id':packet['candidate_id'],
            'mode':'code','steps':2,'reason':decision['reason'],'code_artifact':artifact}
    rows=code.admit_rows(runtime,params,binding)
    assert len(rows)==2 and plain(rows)==payload['rows']
    assert runtime.gate.step==0 and backend.calls==0
    assert payload['source']['task_binding']==binding
    assert len(list((runtime.output/'planner-code').glob('code-*.json')))==1


@pytest.mark.parametrize('change',['step','observation','state','ledger','epoch','leaf','recovery','artifact','closed','remaining'])
def test_stale_or_changed_artifact_is_never_admitted(tmp_path,config,observation,backend,change):
    runtime,packet,binding=bound_runtime(tmp_path,config,observation,backend)
    d=code.decision(runtime,action(packet),packet,binding)
    params={'observation_id':packet['observation_id'],'candidate_id':packet['candidate_id'],'mode':'code',
        'steps':2,'reason':d['reason'],'code_artifact':d['code_artifact']}
    if change=='step':runtime.gate.step=1
    if change=='observation':runtime.planner_observation_sequence+=1
    if change=='state':runtime.observation['state']['left_ee_pose'][0]+=.001
    if change=='ledger':runtime.method.gripper_commands['left']=.5
    if change=='epoch':runtime.teacher.context_controller.generation+=1
    if change=='leaf':binding={**binding,'revision':99}
    if change=='recovery':runtime.context_recovery_pending=True
    if change=='artifact':
        payload=code.validate_artifact(params['code_artifact']);payload['program']['commands'][0]['target']['position'][0]+=.01
        params['code_artifact']['content_json']=code.canonical(payload)
    if change=='closed':runtime.closed=True
    if change=='remaining':runtime.cfg['native_step_limit']=1
    with pytest.raises(ValueError):code.admit_rows(runtime,params,binding)
    assert backend.calls==0


def test_all_waypoints_are_presented_to_existing_eef_guards(tmp_path,config,observation,backend):
    runtime,packet,binding=bound_runtime(tmp_path,config,observation,backend)
    d=code.decision(runtime,action(packet),packet,binding)
    guards=code.guard_decisions(d,packet)
    assert len(guards)==2 and all(g['mode']=='eef' for g in guards)
    assert guards[0]['target']['left']['position'][0]==.205
    assert guards[1]['target']['left']['position'][0]==.21


@pytest.mark.asyncio
@pytest.mark.skipif(not __import__('os').environ.get('OEH_TEST_KERNEL'),reason='explicit real Kernel required')
@pytest.mark.parametrize('outcome',['complete','complete_model_view','terminal_prefix','unknown_second','close_before_first'])
async def test_actual_kernel_code_sequence_known_prefix_unknown_and_close(
        tmp_path,config,observation,backend,monkeypatch,outcome):
    from oeh_policy import stmem_runtime
    from oeh_policy.runtime import Runtime
    from oeh_policy.robodojo_clock import RoboDojoClock
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    from test_multiview import FakeModels,capture
    from test_review_mode import review_config
    from test_planner_mode import envelope
    from test_task_tree_runtime import text_packages,mutation
    from test_task_tree import prepare
    models=FakeModels();cap=capture();cal=tmp_path/'camera.json'
    cal.write_text(json.dumps({'cam_head':{**cap['views'][0]['calibration'],'source':'observation'}}))
    cfg=review_config(config,tmp_path,'http://127.0.0.1:9/v1')
    cfg.update(mode='planner',wall_seconds=60,semmem={'policy':'hierarchical-policy'},
        stmem={**models.cfg,**{key:'/fixture' for key in ('python','da3_checkpoint','sam3_checkpoint')},
            'calibration_file':str(cal),'camera':'cam_head','labels':['charger'],'perception_seconds':.5})
    cfg['review']['planner_code']=True;cfg['review']['limits']={'correction_max_steps':4}
    original_spatial=stmem_runtime.SpatialWorkerClient
    class Spatial(original_spatial):
        async def start(self):self.worker=PerceptionWorker({**models.cfg,'labels':['charger']},self.directory/'perception',models)
        async def request(self,payload,timeout):return self.worker.process(payload)
        async def read_snapshot(self):
            value=await super().read_snapshot();value['perception']='available';return value
    class Primary:
        def __init__(self):self.closed=threading.Event();self.modeled=threading.Event();self.bodies=[]
        def preflight(self):return {'status':'synthetic_ok'}
        def close(self):self.closed.set()
        def create(self,body):
            self.bodies.append(copy.deepcopy(body))
            if len(self.bodies)>1:
                assert outcome=='complete_model_view' and len(self.bodies)==2
                text=json.dumps(body)
                assert 'code_segments' in text and 'code_artifact_id' in text
                assert 'content_json' not in text and 'encoding_rate_scale' not in text
                assert '\"code_artifact\"' not in text  # host payload, unlike compact code_artifact_id
                self.modeled.set();self.closed.wait()
                raise RuntimeError('controlled parked primary closed after model-view proof')
            packages=text_packages(body)
            packet=[p['state_context']['framework_context'] for p in packages if 'state_context' in p][-1]
            sem=[p['semantic_context'] for p in packages if 'semantic_context' in p][-1]
            p=program(command(x=.205),command(x=.21,z=.51,steps=2))
            answer=envelope(action(packet,steps=3,p=p),{'node_id':sem['current_node_id'],'revision':1},mutation([prepare()]))
            return {'id':'synthetic','usage':{'input_tokens':100,'output_tokens':5},'output':[
                {'type':'function_call','name':'robodojo_execute','call_id':'code-call','arguments':json.dumps(answer)}]},[]
    monkeypatch.setattr(stmem_runtime,'SpatialWorkerClient',Spatial)
    primary=Primary();runtime=Runtime(cfg,backend,teacher_model=primary)
    sim=SimpleNamespace(_sim_step_counter=0,physics_dt=.04);clock=RoboDojoClock(SimpleNamespace(sim=sim))
    observation['vision']={v['camera']:{'color':v['rgb'],'stmem_calibration':v['calibration']} for v in cap['views']}
    pending=None
    try:
        await runtime.start();observation['simulation_clock']=clock.sample();await runtime.update_obs(observation)
        rows=await runtime.get_action()
        assert len(rows)==3 and len(primary.bodies)==1 and runtime.gate.step==0
        assert runtime.stmem.geometry_store is None  # Code is independent of the new geometry tool/producer.
        assert rows[0]['left_ee_pose'][0]==pytest.approx(.205)
        assert rows[-1]['left_ee_pose'][2]==pytest.approx(.51)
        if outcome=='close_before_first':
            await runtime.close('controlled_before_code_submission')
            assert runtime.gate.step==0 and runtime.gate.stopped
            return
        for i,row in enumerate(rows):
            ticket=await runtime.before_action(row)
            if outcome=='unknown_second' and i==1:
                await runtime.close('controlled_unknown_code_submission')
                assert runtime.gate.step==1 and runtime.gate.stopped
                with pytest.raises(RuntimeError):await runtime.before_action(rows[-1])
                records=runtime.memory.action_history.query(offset=0,limit=128)['records']
                assert any(r['stage']=='interrupted' and r['evidence'].get('actual_receipt_known') is False for r in records)
                return
            observation['state'].update(copy.deepcopy(row));sim._sim_step_counter+=1
            terminal=outcome=='terminal_prefix' and i==0
            await runtime.after_action(ticket,row,observation['state'],terminal,simulation_clock=clock.sample())
            if terminal:break
            for value in observation['vision'].values():value['stmem_calibration']['capture_sequence']+=1
            observation['simulation_clock']=clock.sample();await runtime.update_obs(observation)
        for _ in range(100):
            if runtime.review.previous is not None:break
            await asyncio.sleep(.01)
        expected=1 if outcome=='terminal_prefix' else 3
        assert runtime.gate.step==expected and runtime.review.previous['mode']=='code'
        assert runtime.review.previous['executed_steps']==expected
        assert runtime.review.counters['code_steps']==expected
        assert runtime.review.previous['code_segments'][0]['acknowledged_rows']==1
        assert runtime.review.previous['code_segments'][1]['acknowledged_rows']==(0 if expected==1 else 2)
        assert all(s['physical_effect_verified'] is False for s in runtime.review.previous['code_segments'])
        assert len(primary.bodies)==1 and backend.calls==0 and backend.updates==[]
        records=runtime.memory.action_history.query(offset=0,limit=128)['records']
        receipts=[r for r in records if r['stage']=='receipt']
        assert len(receipts)==1 and receipts[0]['evidence']['receipt']['executed_steps']==expected
        assert len(receipts[0]['evidence']['acknowledged_rows'])==expected
        assert not any('success' in r['evidence']['receipt'] for r in receipts)
        from oeh_policy.context.reset_seed import action_evidence
        seed_evidence=await action_evidence(runtime)
        assert 'content_json' not in json.dumps(seed_evidence) and 'code_artifact' not in json.dumps(seed_evidence)
        assert len(seed_evidence['records'])==1
        assert len(seed_evidence['records'][0]['evidence']['acknowledged_rows'])==expected
        if outcome=='complete_model_view':
            pending=asyncio.create_task(runtime.get_action())
            assert await asyncio.to_thread(primary.modeled.wait,5)
            assert not pending.done() and runtime.gate.step==3
    finally:
        primary.closed.set()
        await runtime.close('synthetic_code_test_complete')
        if pending is not None:
            pending.cancel()
            try:await pending
            except (asyncio.CancelledError,RuntimeError):pass


def test_code_flag_off_schema_prompt_and_config_are_identical(tmp_path):
    from test_task_tree_runtime import make_runtime
    from oeh_policy.teacher import runtime_prompt,runtime_tool
    runtime=make_runtime(tmp_path);runtime.cfg['mode']='planner'
    before=copy.deepcopy(runtime.cfg);code.validate_config(runtime.cfg);assert runtime.cfg==before
    prompt,tool=runtime_prompt(runtime),runtime_tool(runtime)
    runtime.cfg['review']['planner_code']=False
    assert runtime_prompt(runtime)==prompt and runtime_tool(runtime)==tool
    assert 'oeh.eef-ir.v1' not in prompt and 'code_artifact' not in json.dumps(tool)
    runtime.cfg['review']['planner_code']=True
    tool=runtime_tool(runtime)
    assert 'oeh.eef-ir.v1' in runtime_prompt(runtime)
    assert 'oeh.eef-ir.v1' in json.dumps(tool)
    # Existing ordinary modes keep their same schema even when the option is present.
    assert tool['parameters']['properties']['action']['anyOf'][0]['properties']['mode']['enum']==['edit','eef','home','wam','hold']


@pytest.mark.parametrize('mode,bounded,budget,tree',[
    (mode,bounded,budget,tree) for mode in ('planner','review-stmem')
    for bounded in (False,True) for budget in (False,True) for tree in (False,True)])
def test_code_off_matches_unmodified_initial_contract(tmp_path,mode,bounded,budget,tree):
    import os
    from pathlib import Path
    from test_task_tree_runtime import make_runtime
    from oeh_policy.teacher import runtime_prompt,runtime_tool
    from oeh_policy.perception import public_geometry_query as geometry
    from test_public_geometry_query import GOLDEN_PROMPT_SHA
    # The full rendered baseline when OEH_GEOMETRY_BASELINE_OUTPUTS names one, else the golden hash of the same render.
    baseline=os.environ.get('OEH_GEOMETRY_BASELINE_OUTPUTS')
    key=json.dumps([mode,bounded,budget,tree])
    expected=json.loads(Path(baseline).read_text())[key] if baseline else None
    def check(actual):
        if expected is not None:assert actual==expected
        assert geometry.canonical_sha(actual)==GOLDEN_PROMPT_SHA[key]
    runtime=make_runtime(tmp_path,bounded=bounded,budget=budget);runtime.cfg['mode']=mode
    if not tree:runtime.cfg.pop('semmem')
    check({'prompt':runtime_prompt(runtime),'tool':runtime_tool(runtime)})
    runtime.cfg['review']['planner_code']=False
    check({'prompt':runtime_prompt(runtime),'tool':runtime_tool(runtime)})


def test_real_guard_counts_code_takeover_and_preserves_cumulative_wrist_reference():
    from oeh_policy.review_guard import ReviewGuard
    from test_review_guard import packet,record,BOUNDS,zturn
    guard=ReviewGuard({'enforce':True,'handback_after':1,'wrist_turn_deg':10},32,BOUNDS)
    guard.at_packet(packet(0))
    initial=copy.deepcopy(guard.reference)
    status=guard.at_packet(packet(1,previous=record(0,'code',4),left_q=zturn(5)))
    assert guard.stretch==1 and guard.failed_run==1 and status['handback_required']
    assert guard.reference==initial  # code does not reset the existing cumulative orientation reference


def test_actual_runtime_guard_checks_intermediate_not_only_last_waypoint(tmp_path,config,observation,backend):
    from oeh_policy.review_guard import ReviewGuard
    from oeh_policy.runtime import Runtime
    from test_review_guard import zturn
    runtime,packet,binding=bound_runtime(tmp_path,config,observation,backend)
    runtime.guard=ReviewGuard({'enforce':True,'wrist_turn_deg':10},32,
        {a:runtime.method.bounds(a) for a in ('left','right')})
    runtime.guard.at_packet(packet)
    p=program(command(x=.205),command(x=.21))
    p['commands'][0]['target']['quaternion_wxyz']=list(zturn(15))
    d=code.decision(runtime,action(packet,p=p),packet,binding)
    reason=Runtime.review_guard_refusal(runtime,packet,d,action(packet)['assessment'])
    assert reason is not None and 'wrist' in reason
    assert code.validate_artifact(d['code_artifact'])['program']['commands'][-1]['target']['quaternion_wxyz']==[1,0,0,0]


@pytest.mark.asyncio
async def test_actual_stage_reset_does_not_restore_prepared_code_execution_right(
        tmp_path,config,observation,backend):
    from test_stage_reset_policy import setup,ready,control
    from test_task_tree import update,prepare
    from oeh_policy.contracts import project_observation
    from oeh_policy.teacher import TeacherBrain
    runtime,packet,client,_=setup(tmp_path)
    runtime.cfg.update(mode='planner',action_limits=config['action_limits'],native_step_limit=50)
    runtime.cfg['review']['planner_code']=True
    runtime.method=ReviewMethod(runtime.cfg);runtime.observation=project_observation(observation);runtime.method.seed(runtime.observation['state'])
    runtime.gate=SimpleNamespace(step=0,stopped=False,pending=None)
    runtime.planner_observation_sequence=1;runtime.planner_packet_stamp=(0,1);runtime.observed_step=0
    runtime.planner_observation_ready=asyncio.Event();runtime.planner_observation_ready.set()
    runtime.planner_observation_error=False
    packet.update(native_step=0,candidate_id='cpu-code-routing',remaining_steps=50,task_started=False)
    runtime.review.packet=packet;runtime.review.observation_id=packet['observation_id'];runtime.review.candidate=[]
    runtime.stmem.latest_scene={'frame_id':packet['scene_frame']['frame_id'],'sim_time':packet['sim_time_s']}
    runtime.memory.observe(packet,runtime.observation)
    update(runtime.task_tree,prepare())
    binding={'node_id':runtime.task_tree.current_id,'revision':runtime.task_tree.revision}
    brain=TeacherBrain(runtime,client=client);runtime.teacher=brain
    controller,cid=await ready(brain,packet)
    decision=code.decision(runtime,action(packet),packet,binding)
    artifact=copy.deepcopy(decision['code_artifact'])
    params={'observation_id':packet['observation_id'],'candidate_id':packet['candidate_id'],'mode':'code',
        'steps':2,'reason':decision['reason'],'code_artifact':artifact}
    # This is preparation/admission verification only, NOT a Gate offer/receipt.
    assert len(code.admit_rows(runtime,params,binding))==2 and runtime.gate.step==0
    await controller.dispatch_actions(brain,control(packet),packet,cid,{'count':0},4)
    prepared_seed=json.dumps(controller.stage_seed['body'])
    assert 'content_json' not in prepared_seed and artifact['artifact_id'] not in prepared_seed
    with pytest.raises(code.StaleCodeArtifact):code.admit_rows(runtime,params,binding)
    await brain._call(packet)
    assert controller.generation==1 and controller.thread_id=='new' and not controller.awaiting_delivery
    assert runtime.context_recovery_pending is False
    with pytest.raises(code.StaleCodeArtifact):code.admit_rows(runtime,params,binding)
    assert decision['code_artifact']==artifact and runtime.gate.step==0 and backend.calls==0
