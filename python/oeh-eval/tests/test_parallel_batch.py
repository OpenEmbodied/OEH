import importlib.util,json
from pathlib import Path
from types import SimpleNamespace
import pytest
spec=importlib.util.spec_from_file_location('oeh_batch',Path(__file__).parents[3]/'experiments/review-stmem/batch.py')
batch=importlib.util.module_from_spec(spec);spec.loader.exec_module(batch)


def test_three_jobs_launch_before_any_completion_and_later_job_fills_slot(tmp_path,monkeypatch):
    spawned=[];polled=[]
    class Process:
        def __init__(self,command,**kwargs):
            self.pid=100+len(spawned);spawned.append(command)
        def poll(self):
            polled.append(len(spawned));return 0
    jobs=[{'id':str(i),'lock':str(tmp_path/'matrix.lock.json'),'case':str(i),'timeout_s':600} for i in range(4)]
    monkeypatch.setattr(batch.time,'sleep',lambda _:None)
    assert batch.run({'slots':3,'jobs':jobs,'semmem_paused':True},tmp_path/'out',popen=Process)==0
    assert polled[0]==3 and len(spawned)==4
    final=json.loads((tmp_path/'out/latest.json').read_text())
    assert all(r['status']=='completed' for r in final['setups'])


def test_plan_enforces_parallel_config_and_skips_semmem(tmp_path):
    cfg=tmp_path/'case.json';lock=tmp_path/'matrix.lock.json'
    value={'conditions':{'review':{'compute':{'concurrency':3,'serving':{'mode':'shared','sessions_per_gpu':16}}}}}
    cfg.write_text(json.dumps(value));lock.write_text(json.dumps({'cases':[{'config':str(cfg),'case_id':'press__g0l1'}]}))
    p=batch.plan([lock]);assert len(p['jobs'])==1 and p['slots']==3
    value['conditions']['review']['compute']['concurrency']=1;cfg.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='recompile'):batch.plan([lock])
    value['semmem']={'enforce_guard':False};cfg.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='no enabled jobs'):batch.plan([lock])


def test_trio_preparation_draws_once_and_removes_press_protocol_from_swap_tasks(tmp_path,monkeypatch):
    import sys,yaml
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]/'experiments/review-stmem'))
    import trio as trio_module
    out=tmp_path/'trio'
    m=trio_module.prepare_trio(out,tmp_path/'campaign',tmp_path/'state','NVIDIA L40S','NVIDIA L40S',1234)
    assert [t['task'] for t in m['tasks']]==['press_by_number','swap_T','swap_blocks']
    for t in m['tasks']:
        cfg=yaml.safe_load(Path(t['spec']).read_text());assert cfg['defaults']['compute']['concurrency']==3
        assert len(t['selection']['cases'])==1
        policy=json.loads(Path(cfg['benchmarks']['robodojo']['templates']['review']).read_text())
        assert policy['mode']=='review-stmem' and not policy.get('semmem')
        assert ('task_protocol' in cfg['review'])==(t['task']=='press_by_number')
        assert ('task_protocol' in policy['stmem'])==(t['task']=='press_by_number')
    with pytest.raises(ValueError,match='fresh'):trio_module.prepare_trio(out,tmp_path/'campaign',tmp_path/'state','L40S','L40S',1234)


def test_semmem_trio_has_fixed_history_cases_projection_without_token_cutoffs(tmp_path,monkeypatch):
    import yaml
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]/'experiments/review-stmem'))
    import trio as trio_module
    m=trio_module.prepare_trio(tmp_path/'trio',tmp_path/'campaign',tmp_path/'state','L40S','L40S',1234,'semmem-unlimited')
    assert [t['task'] for t in m['tasks']]==['press_by_number','swap_T','imitate_sorting_sequence']
    assert m['semmem'] is True and [t['selection']['cases'][0]['layout_id'] for t in m['tasks']]==[49,37,38]
    for t in m['tasks']:
        cfg=yaml.safe_load(Path(t['spec']).read_text())
        policy=json.loads(Path(cfg['benchmarks']['robodojo']['templates']['review']).read_text())
        assert policy['semmem']=={'policy':'hierarchical-policy','max_depth':5}
        for review in [cfg['review'],policy['review']]:
            from oeh_policy.contracts import validate_review
            assert validate_review({**review, 'task': t['task']})['teacher']['max_input_chars'] is None
            assert 'llm_token_budget' not in review
            assert review['teacher']['input_context']=={'profile':'bounded-v1','enforce_budget':False}
            assert review['teacher']['max_input_chars'] is None and review['teacher']['max_output_tokens'] is None
        assert ('task_protocol' in cfg['review'])==(t['task']=='press_by_number')
        assert ('task_protocol' in policy['stmem'])==(t['task']=='press_by_number')


def test_semmem_batch_requires_opt_in_and_exact_frozen_policy(tmp_path):
    policy=tmp_path/'policy.json';policy.write_text(json.dumps({'semmem':{'policy':'hierarchical-policy'}}))
    cfg=tmp_path/'case.json';lock=tmp_path/'matrix.lock.json'
    cfg.write_text(json.dumps({'conditions':{'review':{'compute':{'concurrency':3,'serving':{'mode':'shared','sessions_per_gpu':16}},
                                                     'configuration':{'policy_config':str(policy)}}}}))
    lock.write_text(json.dumps({'cases':[{'config':str(cfg),'case_id':'press__g0l1'}]}))
    with pytest.raises(ValueError,match='no enabled jobs'):batch.plan([lock])
    p=batch.plan([lock],allow_semmem=True)
    assert p['semmem_paused'] is False and p['semmem_policy']=='hierarchical-policy'
    batch.validate_plan_policy(p)
    with pytest.raises(ValueError):batch.validate_plan_policy({'semmem_paused':False})
    policy.write_text(json.dumps({'semmem':{'policy':'base-policy'}}))
    with pytest.raises(ValueError,match='frozen hierarchical'):batch.plan([lock],allow_semmem=True)


def test_explicit_semmem_trio_uses_requested_order_and_fixed_blocks_case(tmp_path,monkeypatch):
    import yaml
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]/'experiments/review-stmem'))
    import trio
    tasks=['imitate_sorting_sequence','press_by_number','swap_blocks']
    prepared=trio.prepare_trio(tmp_path/'new-trio',tmp_path/'campaign',tmp_path/'state',
                              'NVIDIA L40S','NVIDIA L40S',20261022,'semmem-unlimited',tasks)
    assert [item['task'] for item in prepared['tasks']]==tasks
    assert [item['selection']['cases'][0]['layout_id'] for item in prepared['tasks']]==[38,49,49]
    for item,limit in zip(prepared['tasks'],[1600,700,700]):
        cfg=yaml.safe_load(Path(item['spec']).read_text())
        policy=json.loads(Path(cfg['benchmarks']['robodojo']['templates']['review']).read_text())
        assert policy['native_step_limit']==limit
        assert policy['semmem']['policy']=='hierarchical-policy'
        assert policy['review']['teacher']['input_context']['enforce_budget'] is False
        assert 'llm_token_budget' not in policy['review']
        assert ('task_protocol' in policy['stmem'])==(item['task']=='press_by_number')
        assert ('task_protocol' in cfg['review'])==(item['task']=='press_by_number')
    for invalid in [tasks[:2],['press_by_number']*3,['missing',*tasks[:2]]]:
        with pytest.raises(ValueError,match='three distinct'):
            trio.prepare_trio(tmp_path/'invalid',tmp_path/'campaign',tmp_path/'state',
                              'NVIDIA L40S','NVIDIA L40S',1,'semmem-unlimited',invalid)
    assert not (tmp_path/'invalid').exists()


def test_stop_request_is_scoped_and_accumulates_without_signalling_stale_pids(tmp_path):
    batch.write(tmp_path/'latest.json',{'setups':[{'setup':'one','case':'press__g0l1'}, {'setup':'two','case':'swap_T__g0l37'}]})
    assert batch.request_stop(tmp_path,'press')['setup_ids']==['one']
    assert batch.request_stop(tmp_path,'swap_T')['setup_ids']==['one','two']
    with pytest.raises(ValueError,match='matching'):batch.request_stop(tmp_path,'unknown')


@pytest.mark.parametrize('timeout',[None,600])
def test_operator_stop_cancels_active_and_queued_jobs_and_exports_partial(tmp_path,monkeypatch,timeout):
    spawned=[];signals=[];exports=[]
    out=tmp_path/'out'
    class Process:
        def __init__(self,*args,**kwargs):self.pid=100;self.code=None;spawned.append(self)
        def poll(self):return self.code
        def wait(self,timeout=None):self.code=-15;return self.code
    monkeypatch.setattr(batch.os,'killpg',lambda pid,sig:signals.append((pid,sig)))
    monkeypatch.setattr(batch.time,'sleep',lambda _:batch.request_stop(out))
    monkeypatch.setattr(batch,'collect_result',lambda job,out:exports.append(job['case']) or [])
    jobs=[{'id':str(i),'lock':str(tmp_path/'matrix.lock.json'),'case':str(i),'timeout_s':timeout} for i in range(2)]
    assert batch.run({'slots':1,'jobs':jobs,'semmem_paused':False,'semmem_policy':'hierarchical-policy'},out,popen=Process)==130
    assert len(spawned)==1 and len(signals)==1 and exports==['0']
    assert all(row['status']=='cancelled' for row in json.loads((out/'latest.json').read_text())['setups'])


def test_usage_monitor_counts_appended_complete_events_once_without_budget(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3]/'experiments/review-stmem'))
    import monitor
    log=tmp_path/'events.jsonl'
    event=lambda kind,payload:json.dumps({'kind':kind,'payload':payload})+'\n'
    log.write_text(event('model_call',{})+event('usage',{'input_tokens':9000000,'output_tokens':10,'cached_input_tokens':8000000}))
    reader=monitor.Events()
    first=reader.read(log)
    assert first['usage']['input_tokens']==9000000
    assert reader.read(log)['usage']['input_tokens']==9000000
    partial=event('usage',{'input_tokens':100,'output_tokens':2})
    with log.open('a') as f:f.write(partial[:-1])
    assert reader.read(log)['counts']['usage']==1
    with log.open('a') as f:f.write('\n')
    final=reader.read(log)
    assert final['counts']['usage']==2 and final['usage']['input_tokens']==9000100
    with log.open('a') as f:f.write(event('usage',{'input_tokens':None,'output_tokens':None}))
    assert reader.read(log)['usage']['complete_reports']==2


def test_null_job_wall_survives_large_elapsed_and_numeric_still_stops(tmp_path,monkeypatch):
    for timeout in (None,10800):
        signals=[]
        class Process:
            pid=123
            def __init__(self,*args,**kwargs):self.polls=0;self.returncode=None
            def poll(self):
                self.polls+=1
                if self.polls>1:self.returncode=0
                return self.returncode
            def wait(self,timeout=None):self.returncode=-15;return self.returncode
        clock=iter([0,20000,20001,20002,20003])
        monkeypatch.setattr(batch.time,'monotonic',lambda:next(clock))
        monkeypatch.setattr(batch.time,'sleep',lambda _:None)
        monkeypatch.setattr(batch.os,'killpg',lambda pid,sig:signals.append((pid,sig)))
        monkeypatch.setattr(batch,'collect_result',lambda *a:[])
        job={'id':'case','case':'case','lock':str(tmp_path/'lock'),'timeout_s':timeout}
        out=tmp_path/str(timeout)
        result=batch.run({'slots':1,'jobs':[job],'semmem_paused':True},out,popen=Process)
        if timeout is None:
            assert result==0 and not signals
            assert not json.loads((out/'result.json').read_text())['jobs'][0].get('status_reason')
        else:
            assert result==-15 and signals
            assert json.loads((out/'result.json').read_text())['jobs'][0]['status_reason']=='batch_job_wall_timeout'


@pytest.mark.parametrize('invalid',[0,-1,True,float('inf'),float('nan'),'none'])
def test_job_wall_rejects_invalid_before_launch(tmp_path,invalid):
    assert batch.job_timeout_s({})==10800
    assert batch.job_timeout_s({'timeout_s':None})is None
    with pytest.raises(ValueError,match='timeout_s'):
        batch.run({'slots':1,'jobs':[{'id':'x','case':'x','timeout_s':invalid}],'semmem_paused':True},tmp_path/'out',popen=lambda *a,**k:pytest.fail('must not launch'))


def test_plan_preserves_explicit_null_from_frozen_condition(tmp_path):
    cfg=tmp_path/'case.json';lock=tmp_path/'matrix.lock.json'
    cfg.write_text(json.dumps({'conditions':{'direct':{'compute':{'concurrency':3,'serving':{'mode':'shared','sessions_per_gpu':16}},'budgets':{'wall_seconds':None}}}}))
    lock.write_text(json.dumps({'cases':[{'config':str(cfg),'case_id':'case'}]}))
    p=batch.plan([lock]);assert p['jobs'][0]['timeout_s']is None
    assert 'Infinity'not in json.dumps(p,allow_nan=False)
