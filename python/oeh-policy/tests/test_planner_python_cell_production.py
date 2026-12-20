"""CPU-only persistent cells and shared planner/real Kernel integration.

Production Teacher hooks are tested without a Teacher subclass or schema monkeypatch.
Controlled model/perception/postobs fixtures are not Native or task-success proof.
"""
import asyncio
import copy
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import sys
from types import SimpleNamespace

import pytest

from oeh_policy.code_execution.planner_cells import PlannerCells, validate_source
from oeh_policy.code_execution.planner_cell_owner import CellConfig, PlannerCellOwner


def test_actual_imports_are_inside_this_frozen_source(record_property):
    import importlib
    root=Path(__file__).resolve().parents[3]
    records={}
    for name in ('oeh_policy.runtime','oeh_policy.teacher','oeh_policy.planner_code',
        'oeh_policy.planner_python_cells','oeh_policy.code_execution.planner_cells',
        'oeh_policy.code_execution.planner_cell_owner','oeh_policy.context.action_contract',
        'oeh_policy.context.action_executor','oeh_policy.context.stage_reset',
        'oeh_policy.context.provider_reconstruction','oeh_sdk'):
        module=importlib.import_module(name);path=Path(module.__file__).resolve()
        assert path.is_relative_to(root)
        records[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    record_property('actual_imports',json.dumps(records,sort_keys=True))


def visible_keys(value):
    if isinstance(value, dict):
        return set(value)|set().union(*(visible_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(visible_keys(v) for v in value))
    if isinstance(value, str) and value.startswith('{'):
        try:return visible_keys(json.loads(value))
        except ValueError:pass
    return set()


def next_message(cells, timeout=10):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        value = cells.poll()
        if value is not None:return value
        time.sleep(.005)
    raise AssertionError('CPU worker did not settle')


@pytest.mark.skipif(sys.platform!="linux",reason="Linux worker rlimit implementation")
def test_real_python_functions_loops_and_variables_persist_across_cells(tmp_path):
    cells = PlannerCells(tmp_path/'worker',enabled=True)
    try:
        cells.submit('one','values=[]\ndef square(x):\n    return x*x\nfor i in range(3):\n    values.append(square(i))\nresult=values')
        assert next_message(cells)['value']==[0,1,4]
        cells.submit('two','result=sum(square(x) for x in values)')
        assert next_message(cells)['value']==17
        again=cells.submit('two','result=sum(square(x) for x in values)')
        assert again['status']=='completed' and cells.active is None
        with pytest.raises(ValueError):cells.submit('two','result=99')
    finally:cells.close()
    assert not cells.process.is_alive()


@pytest.mark.skipif(sys.platform!="linux",reason="Linux worker rlimit implementation")
def test_typed_feedback_controls_actual_python_branch_and_rpc_is_not_reissued(tmp_path):
    cells=PlannerCells(tmp_path/'worker',enabled=True)
    try:
        cells.submit('loop','seen=[]\nfor i in range(2):\n    state=robot.public_state()\n    if state["remaining"]>0:\n        seen.append(state["remaining"])\nresult=seen')
        first=next_message(cells)
        assert first['method']=='public_state' and cells.poll()==first
        cells.reply(first,{'remaining':2})
        second=next_message(cells);assert second['sequence']==first['sequence']+1
        with pytest.raises(RuntimeError):cells.reply(first,{})
        cells.reply(second,{'remaining':1})
        assert next_message(cells)['value']==[2,1]
    finally:cells.close()


@pytest.mark.skipif(sys.platform!="linux",reason="Linux worker rlimit implementation")
def test_type_checks_and_ordering_builtins_run_and_reflection_still_fails(tmp_path):
    cells=PlannerCells(tmp_path/'worker',enabled=True)
    try:
        cells.submit('ok','v={"a":[3,1,2]}\nresult=[isinstance(v,dict),isinstance(v["a"],(list,tuple)),sorted(v["a"]),list(reversed(v["a"])),2 in set(v["a"])]')
        assert next_message(cells)['value']==[True,True,[1,2,3],[2,1,3],True]
        for name,source in (('h','result=hasattr(robot,"cell_id")'),('t','result=type(1)')):
            cells.submit(name,source)
            assert next_message(cells)['error_type']=='NameError'
    finally:cells.close()


@pytest.mark.parametrize('source',['import os','open("x")','robot._call("x",{})',
    'getattr(robot,"pipe")','robot.eef_target.__globals__','robot.foo=1','robot=2',
    'class X: pass','global x'])
@pytest.mark.skipif(sys.platform!="linux",reason="Linux worker rlimit implementation")
def test_policy_restrictions_never_expose_host_handles_or_files(tmp_path,source):
    # Missing builtins (open/getattr) fail inside worker, syntax/attributes fail
    # host validation. This is a language boundary, not an OS sandbox claim.
    cells=PlannerCells(tmp_path/'worker',enabled=True)
    try:
        try:cells.submit('bad',source)
        except ValueError:pass
        else:assert next_message(cells)['status']=='error'
    finally:cells.close()


@pytest.mark.skipif(sys.platform!="linux",reason="Linux worker rlimit implementation")
def test_busy_compute_budget_exception_and_explicit_close_preserve_prefix(tmp_path):
    cells=PlannerCells(tmp_path/'worker',enabled=True,line_budget=100)
    try:
        cells.submit('infinite','while True:\n    x=1')
        with pytest.raises(RuntimeError):cells.submit('other','result=1')
        assert next_message(cells)['error_type']=='RuntimeError'
        cells.submit('pending','robot.public_state()')
        request=next_message(cells);assert request['kind']=='rpc'
        cells.close('explicit_shutdown')
        assert cells.records['pending']['status']=='unknown'
        with pytest.raises(RuntimeError):cells.reply(request,{})
    finally:cells.close()


def test_no_larger_budget_or_implicit_feature_activation():
    with pytest.raises(ValueError):PlannerCells('/never-created-disabled')
    assert CellConfig().enabled is False
    with pytest.raises(ValueError):CellConfig(enabled=True,max_cell_rows=32).validate()


@pytest.mark.skipif(sys.platform!='linux',reason='Linux hard rlimit evidence')
@pytest.mark.parametrize('kind',['cpu_C_builtin','memory_allocation'])
def test_hard_worker_resources_bound_C_heavy_compute_not_LLM_time(tmp_path,kind):
    from oeh_policy.code_execution.planner_cells import WorkerExited
    cells=PlannerCells(tmp_path/'worker',enabled=True,cpu_seconds=1,memory_bytes=256*1024*1024)
    try:
        cells.submit('resource','result=sum(range(10**10))' if kind=='cpu_C_builtin' else 'result=[0]*(10**9)')
        if kind=='cpu_C_builtin':
            with pytest.raises(WorkerExited):next_message(cells,timeout=15)
            cells.process.join(2)
            assert cells.process.exitcode==-9  # RLIMIT_CPU hard SIGKILL.
        else:
            value=next_message(cells)
            assert value['status']=='error' and value['error_type']=='MemoryError'
    finally:cells.close()


@pytest.mark.skipif(sys.platform!='linux',reason='Linux hard rlimit evidence')
def test_worker_budgets_count_from_worker_entry_not_host_main_reimport(tmp_path):
    # Isaac smoke 2026-10-30: the spawn child re-imported the policy server's
    # __main__ (~7 CPU-s, torch mapped) and absolute limits SIGKILLed every cell.
    import subprocess
    host=tmp_path/'heavy_host.py'
    host.write_text('''import json,sys,time
ballast=bytearray(512*1024*1024)  # host mappings a spawn child re-creates
start=time.process_time()
while time.process_time()-start<2.5:pass  # host import CPU charged to the child
from oeh_policy.code_execution.planner_cells import PlannerCells
if __name__=='__main__':
    cells=PlannerCells(sys.argv[1],enabled=True,cpu_seconds=1,memory_bytes=256*1024*1024)
    try:
        cells.submit('light','result=len([0]*(10**6))')
        deadline=time.time()+60
        while not cells.pipe.poll(.1):
            assert cells.process.is_alive() and time.time()<deadline,cells.process.exitcode
        from oeh_policy.code_execution.planner_cells import _receive
        print(json.dumps(_receive(cells.pipe)))
    finally:cells.close()
''')
    done=subprocess.run([sys.executable,str(host),str(tmp_path/'worker')],capture_output=True,text=True,timeout=120,
                        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)})
    assert done.returncode==0,done.stderr[-2000:]
    value=json.loads(done.stdout.strip().splitlines()[-1])
    assert value['status']=='completed' and value['value']==10**6



def cell_program(*,error=False,over=False):
    # Functions, loops and branching execute in Python. Each EEF call blocks on
    # a host actual-Kernel receipt, then reads the NEW committed public state.
    return '''history=[]
def target(state,dx):
    pose=state["current_eef"]["left"]
    return [pose["position"][0]+dx,pose["position"][1],pose["position"][2]]
for index in range('''+('5' if over else '2')+'''):
    state=robot.public_state()
    check={"task_progress":{"verified_completed":[],"currently_attempting":"transport primitive","remaining":["verify"]},
        "current_subgoal":"transport primitive","execution_status":"not_started" if state["native_step"]==0 else "progressing",
        "execution_evidence":"Public EEF and matching receipt; physical effect unknown.",
        "expected_next_intent":"bounded motion","predicted_next_intent":"bounded motion",
        "intent_status":"uncertain","intent_evidence":"No semantic success inference."}
    receipt=robot.eef_target("left",target(state,.002),state["current_eef"]["left"]["quaternion_wxyz"],
        steps=1,gripper="keep",assessment=check)
    if receipt["status"]=="known_receipt":
        history.append(receipt["native_step"])
'''+('raise ValueError("after known prefix")\n' if error else 'result=history\n')


def test_default_off_schema_prompt_and_regions_match_base(tmp_path):
    from test_stage_reset_policy import setup
    from oeh_policy.teacher import TeacherBrain
    from oeh_policy.planner_python_cells import validate_config
    runtime,packet,client,_=setup(tmp_path)
    runtime.cfg['mode']='planner'
    absent=TeacherBrain(runtime,client=client)
    runtime.cfg['review']['planner_python_cells']=False
    false=TeacherBrain(runtime,client=client)
    assert absent.prompt==false.prompt and absent.tool==false.tool
    assert absent.conversation.body()==false.conversation.body()
    assert 'kind:"python_cell"' not in absent.prompt
    assert not any(x.get('properties',{}).get('kind',{}).get('enum')==['python_cell']
                   for x in absent.tool['parameters']['properties']['action']['anyOf'])
    assert not hasattr(absent,'_planner_cell_owner')
    validate_config(runtime.cfg)
    runtime.cfg['review']['planner_python_cells']=1
    with pytest.raises(ValueError):validate_config(runtime.cfg)


def test_large_cell_return_is_projected_without_losing_status_or_authority_boundary():
    from oeh_policy.planner_python_cells import result_projection
    value={'cell_id':'large','status':'completed','acknowledged_rows':2,
        'physical_effect_verified':False,'task_success_verified':False,
        'value':list(range(10000)),'output':'x'*4096}
    before=copy.deepcopy(value);result=result_projection(value)
    assert value==before and result['value'] is None and len(result['output'])==1024
    assert result['value_status'].startswith('omitted_from_context')
    assert result['acknowledged_rows']==2 and not result['task_success_verified']


@pytest.mark.asyncio
async def test_disabled_cell_rejected_before_any_auxiliary_mutation():
    from oeh_policy.context.action_executor import dispatch
    brain=SimpleNamespace(runtime=SimpleNamespace(cfg={'mode':'planner','review':{}}))
    controller=SimpleNamespace(runtime=brain.runtime)
    envelope={'action':{'kind':'python_cell','cell_id':'blocked','code':'result=1','row_budget':0},
              'memory_update':{'must_not_commit':True},'after_action':[]}
    with pytest.raises(ValueError,match='disabled'):
        await dispatch(controller,brain,envelope,{},'undelivered',{'count':0},4)
    assert vars(brain)=={'runtime':controller.runtime}


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'),reason='actual Rust Kernel explicitly required')
@pytest.mark.parametrize('outcome',['complete','persistent_next_cell','error_prefix','compute_budget',
    'over_budget','unknown_second','terminal_first','leaf_changed','ledger_gap_after_scope_change','config_changed','context_reset','duplicate_next_cell','zero_cell_shared_aux_budget','close_compute'])
async def test_production_teacher_actual_cell_dispatch_kernel_and_lifecycle(
        tmp_path,config,observation,backend,monkeypatch,outcome):
    from oeh_policy import stmem_runtime
    from oeh_policy.runtime import Runtime
    from oeh_policy.robodojo_clock import RoboDojoClock
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    from test_multiview import FakeModels,capture
    from test_review_mode import review_config
    from test_task_tree_runtime import text_packages,mutation
    from test_task_tree import prepare
    from test_planner_mode import assessment
    models,cap=FakeModels(),capture();cal=tmp_path/'camera.json'
    cal.write_text(json.dumps({'cam_head':{**cap['views'][0]['calibration'],'source':'observation'}}))
    cfg=review_config(config,tmp_path,'http://127.0.0.1:9/v1')
    cfg.update(mode='planner',wall_seconds=60,semmem={'policy':'hierarchical-policy'},
        stmem={**models.cfg,**{key:'/fixture' for key in ('python','da3_checkpoint','sam3_checkpoint')},
            'calibration_file':str(cal),'camera':'cam_head','labels':['charger'],'perception_seconds':.5})
    cfg['review'].update(planner_code=True,planner_python_cells=True,
        idle_wait={'protocol':'oeh.planner-wait.v1','poll_seconds':20})
    cfg['review']['teacher'].update(api='codex_app_server',max_attempts=1,codex_accounts_file='/fixture/unused-noauth',
        context_policy={'policy':'reset-policy','input_limit':50000,'soft_ratio':.01,'enforce_budget':False})
    original=stmem_runtime.SpatialWorkerClient
    class Spatial(original):
        async def start(self):self.worker=PerceptionWorker({**models.cfg,'labels':['charger']},self.directory/'perception',models)
        async def request(self,payload,timeout):return self.worker.process(payload)
        async def read_snapshot(self):
            value=await super().read_snapshot();value['perception']='available';return value
    monkeypatch.setattr(stmem_runtime,'SpatialWorkerClient',Spatial)
    class Primary:
        def __init__(self):self.bodies=[];self.closed=threading.Event();self.generation=0;self.second=threading.Event()
        def preflight(self):return {'status':'controlled_no_provider'}
        def reset_context(self):self.generation+=1
        def close(self):self.closed.set()
        def create(self,body):
            self.bodies.append(copy.deepcopy(body));number=len(self.bodies)
            packages=text_packages(body)+[json.loads(v['text']) for v in body['input']
                if v.get('type')=='text' and v.get('text','').startswith('{')]
            if number==1:
                sem=[v['semantic_context'] for v in packages if 'semantic_context' in v][-1]
                self.binding={'node_id':'current','revision':sem['revision']+1}
                self.program='cache=[7,11]\n'+cell_program(error=outcome=='error_prefix',over=outcome=='over_budget')
                if outcome=='compute_budget':self.program+='\nresult=sum(range(10**10))'
                if outcome=='close_compute':self.program='while True:\n    state=robot.public_state()'
                action={'kind':'python_cell','cell_id':'first-cell','row_budget':4,'code':self.program}
                update=mutation([prepare()])
                if outcome=='zero_cell_shared_aux_budget':
                    action={'kind':'query_wam','request_id':runtime.review.packet['request_id'],
                        'query_id':'read-only-budget-query','subgoal':'Controlled public EEF proposal only.',
                        'reason':'Verify the shared auxiliary budget without executing WAM.'}
            elif outcome=='zero_cell_shared_aux_budget':
                update=None
                if number<=5:
                    action={'kind':'python_cell','cell_id':'zero-'+str(number),'row_budget':0,'code':'result=1'}
                elif number==6:
                    action={'request_id':runtime.review.packet['request_id'],'mode':'hold','steps':1,
                        'reason':'Explicit primary motion after exhausted auxiliary slots.',
                        'candidate_id':None,'assessment':assessment(first=True),'edit':None,'target':None}
                else:
                    while not self.closed.wait(.01):pass
                    raise RuntimeError('controlled peer intentionally closed')
            elif number==2:
                self.second.set();update=None
                if outcome in ('leaf_changed','config_changed','close_compute'):
                    while not self.closed.wait(.01):pass
                    raise RuntimeError('controlled peer intentionally closed')
                if outcome in ('persistent_next_cell','duplicate_next_cell'):
                    action={'kind':'python_cell','cell_id':'first-cell' if outcome=='duplicate_next_cell' else 'second-cell','row_budget':0,'code':'result=cache'}
                elif outcome=='context_reset':
                    p=runtime.review.packet
                    action={'kind':'context_control','operation':'reset','request_id':p['request_id'],
                        'expected_epoch':0,'execution_history_start_time_s':None,'reason':'Retire cell authority.'}
                else:action={'request_id':runtime.review.packet['request_id'],'mode':'hold','steps':1,
                    'reason':'Explicit next primary hold.','candidate_id':None,'assessment':assessment(),
                    'edit':None,'target':None}
            elif number==3 and outcome in ('persistent_next_cell','context_reset','duplicate_next_cell'):
                update=None
                action={'request_id':runtime.review.packet['request_id'],'mode':'hold','steps':1,
                    'reason':'Explicit post-cell primary hold.','candidate_id':None,'assessment':assessment(),
                    'edit':None,'target':None}
            else:
                while not self.closed.wait(.01):pass
                raise RuntimeError('controlled peer intentionally closed')
            binding=None if action.get('kind')=='context_control' else self.binding
            answer=dict(action=action,memory_update=None,memory_query=[],stmem_working_set=None,
                semmem_update=update,task_binding=binding,after_action=[])
            from jsonschema import validate
            validate(answer,body['output_schema'])
            return {'id':'controlled-'+str(number),'codex':{'thread_id':'controlled-'+str(self.generation)},
                'usage':{'input_tokens':100,'output_tokens':20},'output':[{'type':'function_call',
                    'name':'robodojo_execute','call_id':'primary-'+str(number),'arguments':json.dumps(answer)}]},[]
    primary=Primary();runtime=Runtime(cfg,backend,teacher_model=primary)
    sim=SimpleNamespace(_sim_step_counter=0,physics_dt=.04);clock=RoboDojoClock(SimpleNamespace(sim=sim))
    observation['vision']={v['camera']:{'color':v['rgb'],'stmem_calibration':v['calibration']} for v in cap['views']}
    pending=None;owner=None
    async def observe():
        observation['simulation_clock']=clock.sample();await runtime.update_obs(observation)
    try:
        await runtime.start();await observe()
        if outcome=='zero_cell_shared_aux_budget':
            rows=await asyncio.wait_for(runtime.get_action(),30)
            owner=runtime.teacher._planner_cell_owner
            assert len(rows)==1 and runtime.gate.step==0 and runtime.teacher.calls==6
            assert runtime.teacher.invalid==1 and set(owner.cells.records)=={'zero-2','zero-3','zero-4'}
            assert all(v['status']=='completed' for v in owner.cells.records.values())
            assert backend.calls==1 and len(backend.updates)==1  # Read-only query, no execution.
            assert not any(e['kind']=='native_action_authorized' for e in runtime.events)
            row=rows[0];ticket=await runtime.before_action(row)
            observation['state'].update(copy.deepcopy(row));sim._sim_step_counter+=1
            await runtime.after_action(ticket,row,observation['state'],False,simulation_clock=clock.sample())
            assert runtime.gate.step==1 and len([e for e in runtime.events if e['kind']=='oeh_receipt'])==1
            return
        if outcome=='close_compute':
            pending=asyncio.create_task(runtime.get_action())
            for _ in range(300):
                owner=getattr(runtime.teacher,'_planner_cell_owner',None)
                if owner and owner.cells.pending:break
                await asyncio.sleep(.01)
            assert owner is not None and owner.cells.process.is_alive() and runtime.gate.step==0
            await runtime.close('controlled_close_during_compute')
            assert owner.closed and not owner.cells.process.is_alive()
            return
        count=4 if outcome=='over_budget' else 2
        for i in range(count):
            rows=await asyncio.wait_for(runtime.get_action(),20)
            owner=runtime.teacher._planner_cell_owner
            assert type(runtime.teacher).__name__=='TeacherBrain'
            assert len(rows)==1 and len(primary.bodies)==1
            row=rows[0];ticket=await runtime.before_action(row)
            if outcome=='unknown_second' and i==1:
                await runtime.close('unknown_native_submission')
                assert runtime.gate.step==1 and owner.closed and not owner.cells.process.is_alive()
                assert owner.cells.records['first-cell']['status']=='unknown'
                return
            observation['state'].update(copy.deepcopy(row));sim._sim_step_counter+=1
            terminal=outcome=='terminal_first' and i==0
            await runtime.after_action(ticket,row,observation['state'],terminal,simulation_clock=clock.sample())
            if terminal:
                for _ in range(100):
                    if owner.closed:break
                    await asyncio.sleep(.01)
                assert owner.closed and runtime.gate.step==1
                return
            for view in observation['vision'].values():view['stmem_calibration']['capture_sequence']+=1
            await observe()
            if outcome in ('leaf_changed','ledger_gap_after_scope_change','config_changed') and i==0:
                from oeh_policy.memory.task_tree_runtime import source
                if outcome=='config_changed':
                    runtime.cfg['review']['student_subgoal']=False
                    with pytest.raises(Exception):
                        await asyncio.wait_for(runtime.get_action(),20)
                    assert owner.closed and not owner.cells.process.is_alive()
                    assert runtime.gate.step==1 and len(primary.bodies)==1
                    return
                else:
                    runtime.task_tree.update(mutation([{'operation':'prepare','node_id':'current',
                        'achievement_condition':'Changed public test leaf','required_evidence':[]}],
                        revision=runtime.task_tree.revision,uid='changed-leaf'),
                        source=source(runtime.teacher.context_controller.stage_packet,'changed-leaf'))
                if outcome=='ledger_gap_after_scope_change':
                    runtime.events[:]=[e for e in runtime.events if e['kind']!='oeh_receipt']
                    with pytest.raises(Exception):
                        await asyncio.wait_for(runtime.get_action(),20)
                    assert owner.closed and runtime.gate.step==1 and len(primary.bodies)==1
                    return
                pending=asyncio.create_task(runtime.get_action())
                assert await asyncio.to_thread(primary.second.wait,10)
                assert owner.closed and not owner.cells.process.is_alive() and runtime.gate.step==1
                return
        # Real production Teacher now returns to the SAME primary, not a test
        # subclass or a synthetic extra Context delivery for each primitive.
        rows=await asyncio.wait_for(runtime.get_action(),20)
        assert len(rows)==1 and runtime.gate.step==count
        assert len(primary.bodies)==(3 if outcome in ('context_reset','persistent_next_cell','duplicate_next_cell') else 2)
        text=json.dumps(primary.bodies[1])
        assert 'python_cell_result' in text
        assert not visible_keys(primary.bodies[1]) & {'code_artifact','content_json'}
        assert not any(v['feedback'].get('python_cell_result') for v in runtime.teacher.context_controller.stage_errors.values())
        if outcome=='persistent_next_cell':
            assert runtime.teacher._planner_cell_owner is owner and not owner.closed
            assert owner.cells.records['second-cell']['result']['value']==[7,11]
        if outcome=='context_reset':
            assert owner.closed and not owner.cells.process.is_alive()
            assert runtime.teacher.context_controller.generation==1
            seed=json.dumps(primary.bodies[2])
            assert 'cache=[7,11]' not in seed and 'python_cell_result' in seed
        row=rows[0];ticket=await runtime.before_action(row)
        observation['state'].update(copy.deepcopy(row));sim._sim_step_counter+=1
        await runtime.after_action(ticket,row,observation['state'],False,simulation_clock=clock.sample())
        assert runtime.gate.step==count+1
        events=runtime.teacher.context_controller.stage_records.read()
        assert sum(e['kind']=='python_cell_derived_authority' for e in events)==count
        assert runtime.teacher.calls==len(primary.bodies)
        assert not any(e['kind'] in ('teacher_fatal','teacher_failed') for e in runtime.events)
        assert backend.calls==0 and backend.updates==[]
    finally:
        await runtime.close('controlled_CPU_end')
        if pending is not None:
            pending.cancel();await asyncio.gather(pending,return_exceptions=True)
        if owner is not None:assert not owner.cells.process.is_alive()


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'),reason='actual Rust Kernel explicitly required')
async def test_actual_stdio_reconstruction_retires_worker_after_known_two_row_prefix(
        tmp_path,config,observation,backend,monkeypatch):
    from oeh_policy import stmem_runtime
    from oeh_policy.runtime import Runtime
    from oeh_policy.robodojo_clock import RoboDojoClock
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    from oeh_policy.codex_teacher import CodexClient
    from oeh_policy.planner_wait import ready
    from test_multiview import FakeModels,capture
    from test_review_mode import review_config
    from test_provider_reconstruction import enabled_cfg,assert_new_seed_definitions_are_self_contained
    models,cap=FakeModels(),capture();cal=tmp_path/'camera.json'
    cal.write_text(json.dumps({'cam_head':{**cap['views'][0]['calibration'],'source':'observation'}}))
    cfg=review_config(config,tmp_path,'http://127.0.0.1:9/v1')
    cfg.update(mode='planner',wall_seconds=120,semmem={'policy':'hierarchical-policy'},
        stmem={**models.cfg,**{k:'/fixture' for k in ('python','da3_checkpoint','sam3_checkpoint')},
            'calibration_file':str(cal),'camera':'cam_head','labels':['charger'],'perception_seconds':.5})
    enabled_cfg(cfg);cfg['review'].update(planner_code=True,planner_python_cells=True)
    original=stmem_runtime.SpatialWorkerClient
    class Spatial(original):
        async def start(self):self.worker=PerceptionWorker({**models.cfg,'labels':['charger']},self.directory/'perception',models)
        async def request(self,payload,timeout):return self.worker.process(payload)
        async def read_snapshot(self):
            value=await super().read_snapshot();value['perception']='available';return value
    monkeypatch.setattr(stmem_runtime,'SpatialWorkerClient',Spatial)
    state=tmp_path/'stdio-peer';state.mkdir()
    monkeypatch.setenv('FAKE_CODEX_STATE',str(state));monkeypatch.setenv('FAKE_CODEX_MODELS',cfg['review']['teacher']['model'])
    monkeypatch.setenv('FAKE_CODEX_PLAN',json.dumps([{'python_cell':'cache=[7,11]\n'+cell_program()},
        {'error':'responseStreamDisconnected'},{'mode':'hold'}]))
    monkeypatch.delenv('FAKE_CODEX_WIRE',raising=False)
    peer=Path(__file__).with_name('fake_python_cell_app_server.py')
    client=CodexClient(cfg['review']['teacher'],workdir=tmp_path,prompt='prestart fixture',
        accounts=['/fixture/no-real-auth'],argv_prefix=[sys.executable,str(peer)])
    original_preflight=CodexClient.preflight;preflights=[]
    def preflight(value):
        if value is not client:
            owner=runtime.teacher._planner_cell_owner
            assert owner.closed and not owner.cells.process.is_alive()
            preflights.append({'worker_closed_before_new_process':True,'native_step':runtime.gate.step})
        return original_preflight(value)
    monkeypatch.setattr(CodexClient,'preflight',preflight)
    runtime=Runtime(cfg,backend,teacher_model=client)
    sim=SimpleNamespace(_sim_step_counter=0,physics_dt=.04);clock=RoboDojoClock(SimpleNamespace(sim=sim))
    observation['vision']={v['camera']:{'color':v['rgb'],'stmem_calibration':v['calibration']} for v in cap['views']}
    owner=None
    async def observe():
        observation['simulation_clock']=clock.sample();await runtime.update_obs(observation)
    async def acknowledge(row):
        ticket=await runtime.before_action(row);observation['state'].update(copy.deepcopy(row));sim._sim_step_counter+=1
        await runtime.after_action(ticket,row,observation['state'],False,simulation_clock=clock.sample())
        for view in observation['vision'].values():view['stmem_calibration']['capture_sequence']+=1
        await observe()
    try:
        await runtime.start()
        ready(SimpleNamespace(cfg=runtime.cfg,runtime=runtime,loop=asyncio.get_running_loop()),
            {'protocol':'oeh.planner-wait.v1','episode_id':runtime.episode_id,
             'configuration_sha256':runtime.identity['configuration_sha256']})
        await observe()
        for _ in range(2):
            rows=await asyncio.wait_for(runtime.get_action(),30);assert len(rows)==1
            assert runtime.teacher.calls==1;await acknowledge(rows[0])
        owner=runtime.teacher._planner_cell_owner
        rows=await asyncio.wait_for(runtime.get_action(),40)
        assert len(rows)==1 and runtime.gate.step==2
        assert preflights==[{'worker_closed_before_new_process':True,'native_step':2}]
        assert owner.closed and not owner.cells.process.is_alive()
        brain,c=runtime.teacher,runtime.teacher.context_controller
        assert brain.calls==3 and brain.failed_calls==1 and c.generation==1
        assert brain.client is not client and client.closed.is_set() and client.server is None
        reserved=c.stage_records.read(kind='provider_reconstruction_reserved')
        assert len(reserved)==1 and reserved[0]['payload']['unknown_provider_usage']
        assert reserved[0]['payload']['known_usage_lower_bound']['input_tokens']==17
        starts=[v['params'] for v in map(json.loads,(state/'requests.jsonl').read_text().splitlines())
                if v['method']=='turn/start']
        assert len(starts)==3 and starts[1]['threadId']!=starts[2]['threadId']
        assert_new_seed_definitions_are_self_contained(starts[2]['input'])
        seed=json.dumps(starts[2]['input'])
        assert 'cache=[7,11]' not in seed and 'python_cell_result' in seed
        assert not any(e['kind'] in ('teacher_failed','teacher_fatal') for e in runtime.events)
        await acknowledge(rows[0]);assert runtime.gate.step==3
        assert len([e for e in runtime.events if e['kind']=='oeh_receipt'])==3
        assert backend.calls==0 and backend.updates==[]
    finally:
        await runtime.close('controlled_stdio_cell_reconstruction_end')
        if owner:assert not owner.cells.process.is_alive()

