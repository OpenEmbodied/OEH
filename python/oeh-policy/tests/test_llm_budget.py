import asyncio
import copy
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from oeh_policy.llm_budget import EpisodeLLMBudget,BudgetedClient,LLMTokenBudgetExceeded
from oeh_policy.runtime import Runtime


def budget(tmp_path,limit=100):
    return EpisodeLLMBudget(tmp_path/'llm-token-budget.json',{'limit':limit,'output_reserve':5,'unknown_input_reserve':10})


def test_shared_main_and_perception_usage_counts_output_and_cached_subset_once(tmp_path):
    a=budget(tmp_path);b=budget(tmp_path)
    main=a.reserve('main',20);helper=b.reserve('semantic',20)
    assert not a.update(main,{'input_tokens':40,'output_tokens':5,'input_tokens_details':{'cached_tokens':35}},finished=True)
    assert b.update(helper,{'input_tokens':51,'output_tokens':7},finished=True)
    assert a.status()['reported_input_output']==103 and a.status()['blocked']
    with pytest.raises(LLMTokenBudgetExceeded):a.reserve('main',1)
    with pytest.raises(LLMTokenBudgetExceeded):b.reserve('semantic',1)


def test_concurrent_reservations_and_unknown_failed_requests_cannot_escape_cutoff(tmp_path):
    b=budget(tmp_path,50)
    def reserve(_):
        try:return budget(tmp_path,50).reserve('semantic',20)
        except LLMTokenBudgetExceeded:return None
    with ThreadPoolExecutor(4) as pool:ids=list(pool.map(reserve,range(4)))
    assert len([x for x in ids if x])==2
    rid=next(x for x in ids if x);b.update(rid,None,finished=True)
    assert b.status()['charged_including_unreported_and_inflight']==50
    with pytest.raises(LLMTokenBudgetExceeded):b.check()


def test_wrapper_checks_budget_before_contacting_transport(tmp_path):
    b=budget(tmp_path);rid=b.reserve('main',10);b.update(rid,{'input_tokens':99,'output_tokens':2},finished=True)
    calls=[];client=SimpleNamespace(create=lambda body:calls.append(body),closed=threading.Event())
    guarded=BudgetedClient(client,b,'semantic','fixture')
    with pytest.raises(LLMTokenBudgetExceeded):guarded.create({'input':[]})
    assert calls==[]


def test_codex_live_usage_event_interrupts_and_blocks_every_following_request(tmp_path):
    from oeh_policy.codex_teacher import CodexClient
    raw=CodexClient.__new__(CodexClient);raw.closed=threading.Event();raw.cfg={'max_attempts':1,'request_timeout_s':1,'reasoning_effort':'low'}
    raw.total={};raw.thread_id='thread';raw.account=0;raw.switches=[];raw.rate_limits=None;raw._ensure=lambda:None
    messages=queue.Queue();messages.put({'method':'thread/tokenUsage/updated','params':{'threadId':'thread','tokenUsage':{'total':{'inputTokens':60000,'outputTokens':100}}}})
    requests=[]
    def request(method,params,timeout):
        requests.append(method)
        return {'turn':{'id':'turn'}} if method=='turn/start' else {}
    raw.server=SimpleNamespace(request=request,incoming=messages)
    b=budget(tmp_path,50000);guarded=BudgetedClient(raw,b,'main','fixture')
    body={'transport':'codex_app_server','model':'fixture','input':[],'output_schema':{}}
    with pytest.raises(LLMTokenBudgetExceeded):guarded.create(body)
    assert requests==['turn/start','turn/interrupt']
    assert b.status()['reported_input_output']==60100
    with pytest.raises(LLMTokenBudgetExceeded):guarded.create(body)
    assert requests==['turn/start','turn/interrupt']


def test_global_cutoff_signals_another_client_already_inflight(tmp_path):
    b=budget(tmp_path,50000);entered=threading.Event();raw=SimpleNamespace(closed=threading.Event())
    def create(body):
        entered.set();assert raw.closed.wait(2)
        return {'output':[],'usage':{'input_tokens':1,'output_tokens':1}},[]
    raw.create=create;guarded=BudgetedClient(raw,b,'main','fixture')
    with ThreadPoolExecutor(1) as pool:
        running=pool.submit(guarded.create,{'input':[]})
        assert entered.wait(1)
        rid=b.reserve('semantic',10);b.update(rid,{'input_tokens':50000,'output_tokens':1},finished=True)
        with pytest.raises(LLMTokenBudgetExceeded):running.result(timeout=2)
    assert raw.closed.is_set()


def test_native_action_gate_terminates_before_a_previously_admitted_chunk_continues(tmp_path):
    b=budget(tmp_path);rid=b.reserve('semantic',10);b.update(rid,{'input_tokens':100,'output_tokens':1},finished=True)
    stops=[];runtime=SimpleNamespace(llm_budget=b,gate=SimpleNamespace(stopped=False,stop=stops.append),emit=lambda *a:None)
    with pytest.raises(RuntimeError,match='token budget'):asyncio.run(Runtime.before_action(runtime,{}))
    assert stops==['llm_token_budget_exceeded']


@pytest.mark.asyncio
async def test_each_native_frame_commits_perception_without_any_llm_decision(config,backend,tmp_path):
    from unittest.mock import AsyncMock
    template=json.loads((__import__('pathlib').Path(__file__).parents[1]/'examples/openwam-review-stmem.template.json').read_text())
    cal=tmp_path/'calibration.json';cal.write_text(json.dumps({'cam_head':{'K':[[100,0,2],[0,100,2],[0,0,1]],'world_from_camera':[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],'frame_id':'world','convention':'opencv','units':'m'}}))
    template['stmem'].update(calibration_file=str(cal),identity_mode='legacy')
    kernel=tmp_path/'kernel';kernel.write_text('fixture')
    config.update(mode='review-stmem',review=template['review'],stmem=template['stmem'],max_chunk_steps=32,kernel=str(kernel))
    runtime=Runtime(config,backend);runtime.client=SimpleNamespace(call=AsyncMock())
    import numpy as np
    obs={'vision':{c:{'color':np.zeros((4,4,3),np.uint8)} for c in runtime.contract.review_cameras},'state':{'left_ee_pose':[0,0,.5,1,0,0,0],'right_ee_pose':[0,0,.5,1,0,0,0],'left_ee_joint_state':[1.],'right_ee_joint_state':[1.]},'instruction':'Press buttons'}
    runtime.stmem.observe=AsyncMock(return_value={'entities':[]})
    # Synthetic authoritative clock fixture: native observations must carry physical provenance.
    from decimal import Decimal
    for tick in range(32):
        obs['simulation_clock']={'schema':'oeh.simulation-clock.v1',
            'source':'robodojo.physics_counter','epoch':'synthetic-budget-test',
            'origin_tick':0,'physics_tick':tick,'physics_dt_s':.004,
            'sim_time_s':float(Decimal(tick)*Decimal('.004'))}
        await runtime.update_obs(copy.deepcopy(obs))
    assert runtime.stmem.observe.await_count==32 and runtime.spatial_observation_sequence==32
    assert backend.calls==0 and len(backend.updates)==32
    await runtime._review_packet()
    assert runtime.stmem.observe.await_count==32 and backend.calls==1


def test_budget_monitor_uses_same_review_prompt_core_and_mode_specific_memory_protocol():
    from oeh_policy.teacher import runtime_prompt,prompt_text,execution_contract_prompt
    runtime=SimpleNamespace(cfg={'mode':'review','review':{'teacher':{'input_context':{'profile':'bounded-v1'}},'llm_token_budget':{'limit':5000000}}},contract=SimpleNamespace(benchmark='robodojo'))
    from oeh_policy.teacher import prompt_dir
    terminal=(prompt_dir('robodojo')/'terminal_contract.md').read_text().strip()
    assert runtime_prompt(runtime).startswith(prompt_text(None,'robodojo',review=True))  # R08's prompt, no contract added
    assert 'Active execution contract' not in runtime_prompt(runtime)
    runtime.cfg['mode']='review-stmem'
    prompt=runtime_prompt(runtime)
    assert prompt.startswith(terminal+'\n\n'+execution_contract_prompt(prompt_text(None,'robodojo',memory_policy='stmem'),runtime))
    assert 'Current states of newly seen or changed entities' in prompt and 'stmem_notification' in prompt
    assert 'Unchanged entities, history, working sets and other worker metadata are omitted.' in prompt
    assert 'query current when exact freshness matters' in prompt
    assert 'memory_query snapshot' in prompt


def test_semantic_client_joins_same_episode_budget_and_blocks_before_transport(tmp_path,monkeypatch):
    from oeh_policy.memory.stmem_semantic_client import SemanticClient  # moved out of stmem_perception (F7b)
    from oeh_policy import codex_teacher
    raw=SimpleNamespace(closed=threading.Event(),create=lambda body:pytest.fail('budget must block helper request'))
    monkeypatch.setattr(codex_teacher,'CodexClient',lambda *a,**kw:raw)
    b=budget(tmp_path);rid=b.reserve('main',1);b.update(rid,{'input_tokens':100,'output_tokens':1},finished=True)
    cfg={'api':'codex_app_server','model':'fixture','reasoning_effort':'low','request_timeout_s':10,'llm_token_budget':b.cfg,'llm_token_budget_file':str(b.path)}
    semantic=SemanticClient(cfg,tmp_path/'semantic')
    import time
    with pytest.raises(LLMTokenBudgetExceeded):semantic.ask('fixture',[],time.monotonic()+20,interaction={'purpose':'first_entity_description','request_id':'legacy-fixture'})
    assert semantic.last_status['error_type']=='LLMTokenBudgetExceeded'


def test_new_total_budget_allows_persistent_context_above_old_per_call_cap(tmp_path):
    b=budget(tmp_path,5000000)
    raw=SimpleNamespace(closed=threading.Event(),create=lambda body:({'output':[],'usage':{'input_tokens':20000,'output_tokens':100}},[]))
    guarded=BudgetedClient(raw,b,'main','fixture')
    guarded.history_proxy=50000
    guarded.create({'transport':'codex_app_server','input':[],'output_schema':{}})
    assert b.status()['reported_input_output']==20100 and not b.status()['blocked']


def test_account_handoff_counts_each_attempt_usage_in_shared_cutoff(tmp_path):
    b=budget(tmp_path,5000000);raw=SimpleNamespace(closed=threading.Event())
    def create(body):
        raw.before_model_turn();raw.model_usage_observer({'input_tokens':120,'output_tokens':10})
        # A provider refusal/account handoff still consumed the first attempt.
        raw.before_model_turn();raw.model_usage_observer({'input_tokens':180,'output_tokens':20})
        return {'output':[],'usage':{'input_tokens':180,'output_tokens':20}},[]
    raw.create=create
    BudgetedClient(raw,b,'main','fixture').create({'transport':'codex_app_server','input':[],'output_schema':{}})
    assert b.status()['reported_input_output']==330
    assert len(json.loads(b.path.read_text())['requests'])==2


@pytest.mark.parametrize('steps,expected',[(350,3500000),(400,4000000),(700,7000000),(1400,14000000)])
def test_total_allowance_scales_by_configured_native_step_limit(steps,expected):
    from oeh_policy.llm_budget import resolve
    cfg=resolve({'limit':7000000,'reference_steps':700},steps)
    assert cfg['limit']==expected
    assert resolve({},steps)==cfg
    assert cfg['scaling']=={'base_limit':7000000,'reference_steps':700,'native_step_limit':steps}
    assert resolve(cfg,steps)==cfg # freeze + runtime validation cannot scale twice
    assert resolve(cfg,700)['limit']==7000000


def test_scaling_can_use_an_explicit_different_reference_and_rejects_bad_provenance():
    from oeh_policy.llm_budget import resolve,validate
    assert resolve({'limit':5000000,'reference_steps':400},200)['limit']==2500000
    for bad in [0,False,-1,2.5]:
        with pytest.raises(ValueError):resolve({},bad)
        with pytest.raises(ValueError):resolve({'reference_steps':bad},400)
    invalid=resolve({},350);invalid['scaling']['base_limit']+=700
    with pytest.raises(ValueError,match='provenance'):validate(invalid)


def test_effective_scaling_is_frozen_in_policy_validation_and_episode_ledger(config,tmp_path):
    from oeh_policy.contracts import validate_config
    template=json.loads((__import__('pathlib').Path(__file__).parents[1]/'examples/openwam-review-stmem.template.json').read_text())
    config.update(mode='review',review=template['review'],native_step_limit=400)
    config['review']['llm_token_budget']={'limit':7000000,'reference_steps':700}
    config['review']['teacher']['max_attempts']=1
    checked=validate_config(config)
    effective=checked['review']['llm_token_budget']
    assert effective['limit']==4000000
    assert validate_config(checked)['review']['llm_token_budget']==effective
    ledger=EpisodeLLMBudget(tmp_path/'scaled-ledger.json',effective)
    status=ledger.status()
    assert status['limit']==4000000 and status['scaling']['native_step_limit']==400
    rid=ledger.reserve('main',100)
    assert ledger.update(rid,{'input_tokens':3999999,'output_tokens':1},finished=True)
    with pytest.raises(LLMTokenBudgetExceeded):ledger.reserve('main',1)
