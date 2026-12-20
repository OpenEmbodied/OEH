import copy
import json
from concurrent.futures import ThreadPoolExecutor
import pytest
from oeh_policy.input_context import validate,packet,spatial,input_estimate,PROMPT
from oeh_policy.input_budget import InputBudget,InputBudgetExceeded
from oeh_policy.review import tool_spec
from oeh_policy.stmem_runtime import tool


def test_cross_process_style_reservations_keep_failures_and_bound_total(tmp_path):
    cfg=validate({});cfg.update(main_call_input_limit=100,main_call_limit=2,episode_input_limit=200)
    path=tmp_path/'input-budget.json'
    def reserve(_):
        try:return InputBudget(path,cfg).reserve('main',50)
        except InputBudgetExceeded:return None
    with ThreadPoolExecutor(4) as pool:ids=list(pool.map(reserve,range(4)))
    assert len([i for i in ids if i])==2
    rid=next(i for i in ids if i);ledger=InputBudget(path,cfg);ledger.settle(rid,{'input_tokens':50})
    assert sum(r['charged'] for r in json.loads(path.read_text())['requests'].values())==200
    with pytest.raises(InputBudgetExceeded):ledger.reserve('main',20)
    ledger.settle(rid,{'input_tokens':150})
    assert json.loads(path.read_text())['blocked']


def test_budget_config_envelope_and_per_call_fail_closed(tmp_path):
    cfg=validate({})
    assert cfg['main_call_input_limit']==15000 and cfg['episode_input_limit']==5000000
    assert cfg['main_call_limit']*cfg['main_call_input_limit']+cfg['semantic_call_limit']*cfg['semantic_call_input_limit']==3144000
    with pytest.raises(ValueError):validate({'episode_input_limit':1000})
    with pytest.raises(ValueError):validate({'episode_input_limit':2850000})
    ledger=InputBudget(tmp_path/'b.json',cfg)
    assert ledger.reserve('main',15000)
    with pytest.raises(InputBudgetExceeded):ledger.reserve('main',15001)


def test_explicit_budget_overrides_are_preserved():
    cfg=validate({'main_call_input_limit':13500,'episode_input_limit':2850000})
    assert cfg['main_call_input_limit']==13500 and cfg['episode_input_limit']==2850000


def test_context_projection_keeps_execution_and_evidence_while_excluding_archive_noise():
    p={'request_id':'r','candidate_id':'c','current_eef':{'left':[.123456]},
       'images':[{'sha256':'large_metadata'}],'student_proposal':{'rows':32,'table':[[i,0,0] for i in range(32)],'diagnostics':{'left':{}}},
       'previous_result':{'executed_steps':4,'assessment':{'task_progress':{'remaining':['x']}}}}
    before=copy.deepcopy(p);compact=packet(p,4)
    assert p==before and len(compact['student_proposal']['table'])==4 and compact['student_proposal']['rows']==32
    assert 'images' not in compact and compact['previous_result']['assessment']==p['previous_result']['assessment']
    s=spatial({'entities':[{'entity_id':'e','box':{'R':[[1.,0.,0.]],'center':[.12345678],'dimensions':[.2],'points':1000,'fit':'verbose'},'geometry_provenance':{'extra':'x'}}]})
    assert s['entities'][0]['box']['center']==[.1235] and 'points' not in s['entities'][0]['box']
    assert 'geometry_provenance' not in s['entities'][0]


# The bounded prompt and tool alone estimate 16255 tokens, over the default 15000-token per-call limit. Raising the
# default changes validate_config (and every configuration digest); shrinking the prompt changes what the model reads.
@pytest.mark.xfail(strict=True, reason="Inherited defect, awaiting decision (frozen commits fail the same way): bare bounded prompt + tool estimate 16255 > default limit 15000")
def test_bare_bounded_prompt_and_tool_fit_the_default_call_limit():
    cfg=validate({})
    assert input_estimate({'input':[]},PROMPT,tool(tool_spec()),cfg)['estimated_input']<=cfg['main_call_input_limit']


@pytest.mark.asyncio
async def test_budget_rejection_happens_before_provider_call(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from oeh_policy.teacher import TeacherBrain,Conversation,TeacherFatal
    brain=TeacherBrain.__new__(TeacherBrain);cfg=validate({})
    brain.cfg={'model':'fixture','reasoning_effort':'low','input_context':cfg}
    brain.runtime=SimpleNamespace(cfg={},closed=False,output=tmp_path,emit=lambda *args:None)
    brain.calls=0;brain.failed_calls=0;brain._input_history_tokens=0
    brain.prompt=PROMPT;brain.tool=tool(tool_spec());brain.directory=tmp_path/'teacher';brain.directory.mkdir()
    brain.conversation=Conversation(brain.cfg,'fixture',brain.prompt,brain.tool)
    brain.conversation.add_packet('small observation',[])
    brain.client=SimpleNamespace(create=Mock(side_effect=AssertionError('must not contact provider')))
    brain.input_ledger=InputBudget(tmp_path/'budget.json',{**cfg,'main_call_input_limit':100})
    with pytest.raises(TeacherFatal):await brain._call({'request_id':'r'})
    brain.client.create.assert_not_called()


@pytest.mark.asyncio
async def test_codex_budget_counts_raw_reply_instead_of_escaped_log_wrapper(tmp_path):
    from types import SimpleNamespace
    from oeh_policy.codex_teacher import CodexConversation
    from oeh_policy.teacher import TeacherBrain
    from oeh_policy.input_context import text_tokens
    cfg=validate({});brain=TeacherBrain.__new__(TeacherBrain)
    brain.cfg={'api':'codex_app_server','model':'fixture','reasoning_effort':'low','input_context':cfg}
    brain.runtime=SimpleNamespace(cfg={},closed=False,output=tmp_path,emit=lambda *a:None)
    brain.prompt='fixture';brain.tool=tool_spec();brain.calls=brain.failed_calls=0;brain._input_history_tokens=0
    brain.tokens={'input':0,'cached_input':0,'output':0,'reasoning':0};brain.cost=0
    brain.directory=tmp_path/'teacher';brain.directory.mkdir()
    brain.conversation=CodexConversation(brain.cfg,'episode','fixture',brain.tool)
    brain.conversation.add_packet('new input',[])
    raw='{"assessment":{"reason":"This is a quoted JSON reply","steps":32}}'
    reply=[{'type':'function_call','call_id':'c','arguments':raw}]
    body=brain.conversation.body();expected=input_estimate(body,brain.prompt,brain.tool,cfg)
    brain.input_ledger=InputBudget(tmp_path/'budget.json',cfg)
    brain.client=SimpleNamespace(create=lambda body:({'output':reply,'usage':{'input_tokens':100,'output_tokens':20}},[]))
    await brain._call({'request_id':'r'})
    assert brain._input_history_tokens==expected['parts']['current_input']+expected['parts']['images_estimate']+text_tokens(raw)
    assert text_tokens(raw)<text_tokens(reply)
