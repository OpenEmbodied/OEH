"""Explicit null turn deadlines keep progress/final delivery and lifecycle guards."""
import copy
import json
import queue
import threading
from types import SimpleNamespace

import pytest

from oeh_policy import codex_teacher
from oeh_policy.contracts import validate_review
from oeh_policy.teacher import TeacherUnavailable
from test_codex_teacher import fake, client, first_body, teacher_cfg, requests


def review(api='codex_app_server', **changes):
    credential='codex_accounts_file' if api=='codex_app_server' else 'api_key_file'
    return {'call_seconds':90,'hold_reserve_s':12,'teacher_max_wait_s':900,'turn_seconds':1800,
            'teacher':{'api':api,'model':'gpt-6-luna','reasoning_effort':'xhigh',credential:'/fixture/accounts','max_attempts':1,**changes}}


def test_null_is_explicit_python_codex_opt_in_and_finite_default_is_unchanged():
    assert validate_review(review(request_timeout_s=None))['teacher']['request_timeout_s'] is None
    assert validate_review(review())['teacher']['request_timeout_s']==150
    assert validate_review(review(request_timeout_s=.5))['teacher']['request_timeout_s']==.5


@pytest.mark.parametrize('value',[True,False,0,-1,float('nan'),float('inf'),'150'])
def test_invalid_timeouts_stay_rejected(value):
    with pytest.raises(ValueError,match='request_timeout_s'):
        validate_review(review(request_timeout_s=value))


@pytest.mark.parametrize('cfg',[review(api='openai_responses',request_timeout_s=None),
                                review(channel='brain',request_timeout_s=None)])
def test_null_cannot_leak_to_unsupported_transports(cfg):
    with pytest.raises(ValueError,match='null.*Python Codex'):
        validate_review(copy.deepcopy(cfg))


def stub(monkeypatch, messages, *, advance_s=200, closed=False):
    raw=codex_teacher.CodexClient.__new__(codex_teacher.CodexClient)
    raw.cfg={'request_timeout_s':None,'reasoning_effort':'xhigh','interrupt_grace_s':30}
    raw.thread_id='thread';raw.total={};raw.closed=threading.Event();raw.rate_limits=None
    if closed:raw.closed.set()
    clock=[0.];calls=[]
    monkeypatch.setattr(codex_teacher.time,'monotonic',lambda:clock[0])
    class Incoming:
        def get(self,timeout):
            assert 0<timeout<=1
            clock[0]+=advance_s
            if not messages:raise queue.Empty
            result=messages.pop(0)
            if result is None:raise queue.Empty
            return result
    def request(method,params,timeout):
        calls.append(method)
        return {'turn':{'id':'turn'}} if method=='turn/start' else {}
    raw.server=SimpleNamespace(request=request,incoming=Incoming())
    return raw,calls,clock


def message(method, **params):
    return {'method':method,'params':{'threadId':'thread',**params}}


def test_null_waits_beyond_150_seconds_through_progress_and_final(monkeypatch):
    events=[message('item/completed',item={'type':'reasoning'}),
            message('item/completed',item={'type':'agentMessage','text':'{"final":true}'}),
            message('thread/tokenUsage/updated',tokenUsage={'total':{'inputTokens':100,'outputTokens':20}}),
            message('turn/completed',turn={'id':'turn','status':'completed'})]
    raw,calls,clock=stub(monkeypatch,events)
    turn,final,_,usage=raw._turn({'input':[],'output_schema':{}})
    assert clock[0]==800 and turn['status']=='completed' and json.loads(final)=={'final':True}
    assert calls==['turn/start'] and usage['input_tokens']==100


def test_null_still_honors_explicit_close(monkeypatch):
    raw,calls,_=stub(monkeypatch,[message('turn/completed',turn={'id':'turn','status':'interrupted'})],closed=True)
    turn,_,_,_=raw._turn({'input':[],'output_schema':{}})
    assert turn['status']=='interrupted' and calls==['turn/start','turn/interrupt']


def test_null_close_has_bounded_interrupt_grace(monkeypatch):
    raw,calls,clock=stub(monkeypatch,[],advance_s=10,closed=True)
    with pytest.raises(TimeoutError,match='after an interrupt'):
        raw._turn({'input':[],'output_schema':{}})
    assert clock[0]==30 and calls==['turn/start','turn/interrupt']


def test_null_does_not_hide_process_death(monkeypatch):
    raw,calls,_=stub(monkeypatch,[message('__closed__')])
    with pytest.raises(RuntimeError,match='exited during a turn'):
        raw._turn({'input':[],'output_schema':{}})
    assert calls==['turn/start']


def test_null_does_not_change_finite_absolute_deadline(monkeypatch):
    raw,calls,_=stub(monkeypatch,[message('item/completed',item={'type':'reasoning'}),
                                message('turn/completed',turn={'id':'turn','status':'interrupted'})])
    raw.cfg['request_timeout_s']=150
    assert raw._turn({'input':[],'output_schema':{}})[0]['status']=='interrupted'
    assert calls==['turn/start','turn/interrupt']


def test_actual_app_server_delivers_once_without_wall_interrupt(fake,tmp_path):
    state,plan=fake;plan({'sleep':.2,'mode':'student','steps':3})
    teacher=client(tmp_path,request_timeout_s=None,max_attempts=1)
    try:
        data,errors=teacher.create(first_body(codex_teacher.CodexConversation(teacher_cfg(), 'ep','prompt')))
        assert data['status']=='completed' and data['output'] and not errors
        assert [r['method'] for r in requests(state)].count('turn/start')==1
        assert 'turn/interrupt' not in [r['method'] for r in requests(state)]
    finally:teacher.close()


def test_actual_app_server_provider_error_is_still_reported_once(fake,tmp_path):
    state,plan=fake;plan({'error':'serverOverloaded'})
    teacher=client(tmp_path,request_timeout_s=None,max_attempts=1)
    try:
        with pytest.raises(TeacherUnavailable) as caught:
            teacher.create(first_body(codex_teacher.CodexConversation(teacher_cfg(), 'ep','prompt')))
        assert caught.value.errors[0]['code']=='serverOverloaded'
        assert len(caught.value.errors)==1 and not caught.value.errors[0]['retry']
        assert [r['method'] for r in requests(state)].count('turn/start')==1
        assert 'turn/interrupt' not in [r['method'] for r in requests(state)]
    finally:teacher.close()


def test_null_allows_exact_replay_retries():
    # A null deadline never interrupts a turn; only a provider-failed turn is reverted and replayed.
    validate_review(review(request_timeout_s=None,max_attempts=2))


def test_null_waits_through_idle_polls_without_wall_interruption(monkeypatch):
    raw,calls,clock=stub(monkeypatch,[None,None,
        message('item/completed',item={'type':'agentMessage','text':'final'}),
        message('turn/completed',turn={'id':'turn','status':'completed'})])
    assert raw._turn({'input':[],'output_schema':{}})[1]=='final'
    assert clock[0]==800 and calls==['turn/start']


def test_null_cannot_silently_enable_inflight_hard_episode_token_cutoff():
    cfg=review(request_timeout_s=None)
    cfg['llm_token_budget']={'limit':5000000}
    with pytest.raises(ValueError,match='null.*llm_token_budget'):
        validate_review(cfg)
