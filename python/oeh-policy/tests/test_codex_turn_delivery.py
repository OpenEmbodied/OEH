"""Actual Codex bridge delivery diagnostics; synthetic RPC, no model/process."""
import copy
import hashlib
import json
from pathlib import Path
import queue
import threading

import pytest

from oeh_policy.codex_teacher import CodexClient, TURN_DELIVERY_SCHEMA, public_turn_delivery
from oeh_policy.teacher import TeacherBrain, TeacherUnavailable


class Server:
    def __init__(self, messages, start_error=None):
        self.incoming=queue.Queue();self.requests=[];self.process=None;self.start_error=start_error
        for message in messages:self.incoming.put(message)
    def request(self,method,params,timeout):
        self.requests.append((method,copy.deepcopy(params)))
        assert method=='turn/start'
        if self.start_error:raise self.start_error
        return {'turn':{'id':'turn'}}
    def refuse(self,message):raise AssertionError('fixture has no executable server tool')


def terminal(status='failed',thread='thread',turn='turn',code='responseStreamDisconnected'):
    row={'method':'turn/completed','params':{'turn':{'id':turn,'status':status}}}
    if thread is not None:row['params']['threadId']=thread
    if status=='failed':row['params']['turn']['error']={'codexErrorInfo':code,'message':'synthetic fixture'}
    return row


def client(messages=(),*,start_error=None):
    c=CodexClient.__new__(CodexClient)
    c.cfg={'request_timeout_s':None,'max_attempts':1,'reasoning_effort':'low'}
    c.closed=threading.Event();c.total={};c.thread_id='thread';c.thread_ready=True;c.thread_path=None
    c.prompt='fixture';c.account=0;c.switches=[];c.rate_limits={};c.account_registry_events=[]
    c.server=Server(messages,start_error);c._ensure=lambda:None
    return c


BODY={'input':[],'output_schema':{'type':'object'}}


def failure(c):
    with pytest.raises(TeacherUnavailable)as exc:c.create(BODY)
    return exc.value.errors[-1]


def test_failed_terminal_has_public_accepted_and_terminal_identity_no_recovery_or_retry():
    c=client([terminal()]);e=failure(c);d=e['turn_delivery']
    assert e['code']=='responseStreamDisconnected'and not e['retry']and not e['fatal']
    assert d=={'schema':TURN_DELIVERY_SCHEMA,'scope':'local_turn_transport_only',
        'thread_id':'thread','turn_id':'turn','start_acknowledged':True,
        'terminal_type':'turn/completed','terminal_thread_id':'thread','terminal_turn_id':'turn',
        'terminal_status':'failed','terminal_error_code':'responseStreamDisconnected',
        'matching_terminal':True,'terminal_thread_matches':True,'local_result_delivered':False}
    assert len(c.server.requests)==1


def test_eof_after_ack_is_unknown_without_a_terminal_even_if_prior_metadata_existed():
    c=client([{'method':'__closed__'}]);c._turn_delivery={'old':'must disappear'}
    e=failure(c);d=e['turn_delivery']
    assert e['code']=='app_server_channel_closed'and e['delivery_state']=='unknown'
    assert d['start_acknowledged']and d['turn_id']=='turn'
    assert not d['matching_terminal']and not d['terminal_thread_matches']
    assert d['terminal_type']is d['terminal_status']is d['terminal_error_code']is None


@pytest.mark.parametrize('stale',[terminal(thread='another-thread'),terminal(turn='another-turn')])
def test_wrong_terminal_never_becomes_matching_delivery(stale):
    c=client([stale,{'method':'__closed__'}]);d=failure(c)['turn_delivery']
    assert not d['matching_terminal']and d['terminal_turn_id']is None


def test_absent_terminal_thread_preserves_existing_compatibility_but_records_not_explicitly_matched():
    c=client([terminal(thread=None)]);e=failure(c);d=e['turn_delivery']
    assert e['type']=='codex_turn_failed'and d['matching_terminal']
    assert d['terminal_thread_id']is None and not d['terminal_thread_matches']


@pytest.mark.parametrize('error',[TimeoutError('fixture no start ACK'),OSError('fixture start failed')])
def test_no_start_ack_never_inherits_old_turn_metadata(error):
    c=client(start_error=error);c._turn_delivery={'turn_id':'old-turn','start_acknowledged':True}
    d=failure(c)['turn_delivery']
    assert d['thread_id']=='thread'and d['turn_id']is None
    assert not d['start_acknowledged']and not d['matching_terminal']


def test_account_switch_clears_old_ack_before_the_next_unacknowledged_attempt():
    c=client([terminal(code='usageLimitExceeded')])
    def switch(code):
        assert code=='usageLimitExceeded'
        c.account=1;c.thread_id='next-account-thread';c.server=Server([],OSError('fixture no ACK'))
        return True
    c._switch_account=switch
    with pytest.raises(TeacherUnavailable)as exc:c.create(BODY)
    first,second=exc.value.errors
    assert first['turn_delivery']['thread_id']=='thread'and first['turn_delivery']['matching_terminal']
    assert second['turn_delivery']['thread_id']=='next-account-thread'
    assert second['turn_delivery']['turn_id']is None and not second['turn_delivery']['start_acknowledged']
    assert not second['retry']and c.account==1


def test_successful_call_public_shape_is_unchanged_and_metadata_is_not_injected_into_prompt_or_output():
    final='{"action":null}'
    c=client([{'method':'item/completed','params':{'threadId':'thread',
        'item':{'type':'agentMessage','text':final}}},terminal('completed')])
    data,errors=c.create(BODY)
    assert not errors and data['output']==[{'type':'function_call','call_id':'turn',
        'name':'robodojo_execute','arguments':final}]
    assert set(data)=={'id','status','output','usage','codex'}
    assert set(data['codex'])=={'account','thread_id','duration_ms','native_items',
        'compaction_telemetry_enabled','rate_limits','switches'}
    assert 'turn_delivery'not in data and 'turn_delivery'not in c.server.requests[0][1]
    assert c._turn_delivery['local_result_delivered']is True


def test_safe_metadata_projection_removes_extra_fields_and_rejects_malformed_schema_or_types():
    d=failure(client([terminal()]))['turn_delivery']
    supplied={**d,'native_items':['synthetic forbidden field'],'reasoning':'synthetic forbidden field',
              'auth':'synthetic forbidden field','message':'synthetic provider text'}
    assert public_turn_delivery(supplied)==d
    for patch in ({'schema':'future'},{'start_acknowledged':1},{'turn_id':[]},{'scope':'physical_execution'}):
        assert public_turn_delivery({**supplied,**patch})is None
    assert public_turn_delivery(None)is None


def test_actual_stage_failure_journals_allowlisted_metadata_and_stays_fatal_broken(tmp_path):
    from test_task_tree_runtime import make_runtime
    r=make_runtime(tmp_path,api='codex_app_server')
    r.cfg['review']['teacher']['max_attempts']=1
    r.cfg['review']['teacher']['context_policy']={'policy':'reset-policy','input_limit':50000,'soft_ratio':.5}
    unopened=client();unopened.thread_id=None;unopened.thread_ready=False
    brain=TeacherBrain(r,client=unopened);controller=brain.context_controller
    e=failure(client([terminal()]));e['turn_delivery']['native_items']=['synthetic discarded']
    e['turn_delivery']['reasoning']='synthetic discarded';e['message']='synthetic discarded'
    controller.stage_failure(TeacherUnavailable('fixture',[None,e]))
    rows=controller.stage_records.read(kind='delivery_unknown');assert len(rows)==1
    payload=rows[0]['payload'];recorded=payload['provider_errors'][0]
    assert recorded['turn_delivery']==public_turn_delivery(e['turn_delivery'])
    assert not({'native_items','reasoning','message','auth'}&set(recorded['turn_delivery']))
    assert 'message'not in recorded
    assert controller.broken and controller.requires_recovery and controller.discard_response
    assert controller.stage_phase=='unknown'and r.context_recovery_pending
    assert payload['diagnostics_do_not_authorize_replay']is True


@pytest.mark.parametrize('task_tree',[False,True])
@pytest.mark.parametrize('planner',[False,True])
def test_offline_diagnostic_contract_is_excluded_with_exact_existing_model_text(task_tree,planner):
    from oeh_policy.llm_contract import interaction_contract
    expected=json.loads((Path(__file__).parent/'fixtures/codex-turn-delivery-prompt-sha256.json').read_text())
    text=interaction_contract(task_tree=task_tree,planner=planner)
    assert 'oeh.codex-turn-delivery.v1'not in text
    assert hashlib.sha256(text.encode()).hexdigest()==expected[f'tree_{task_tree}_planner_{planner}']
