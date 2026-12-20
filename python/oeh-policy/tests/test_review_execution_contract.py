"""Initial holds are not task execution; configured bounds reach every teacher lane."""
import copy
from types import SimpleNamespace
import pytest
from oeh_policy import review
from oeh_policy.teacher import runtime_prompt,runtime_tool
from test_review_guard import packet
from test_review_mode import assessment,empty_fields


def answer(p,status='not_started',mode='student',steps=4):
    a=assessment();a['execution_status']=status
    if mode=='eef':a['intent_status']='misaligned'
    return {'request_id':p['request_id'],'mode':mode,'steps':steps,'reason':'Perform the requested safe prefix.',
            'assessment':a,**empty_fields(p)}


def test_hold_only_first_task_observation_and_query_retry_accept_not_started():
    p=packet(5,step=5);p.update(task_started=False,sim_time_s=.2)
    limits={**review.DEFAULT_LIMITS,'correction_max_steps':4}
    assert review.validate_teacher_response(answer(p),p,limits)['steps']==4
    # Retrying a query/invalid decision does not begin execution either.
    assert review.validate_teacher_response(answer(p),p,limits)['steps']==4
    p['task_started']=True
    with pytest.raises(ValueError,match='not_started'):review.validate_teacher_response(answer(p),p,limits)
    assert review.validate_teacher_response(answer(p,'progressing'),p,limits)


def test_configured_eef_limit_reaches_prompt_schema_and_executor():
    runtime=SimpleNamespace(cfg={'mode':'review-stmem','review':{'limits':{'correction_max_steps':4}}},
        method=SimpleNamespace(arms=('left','right'),gripper=True),contract=SimpleNamespace(benchmark='robodojo'))
    prompt=runtime_prompt(runtime);steps=runtime_tool(runtime)['parameters']['properties']['action']['anyOf'][0]['properties']['steps']
    assert '`eef`: 1–4' in prompt and '`eef`: 1–5' not in prompt
    assert 'eef=1..4' in prompt and 'edit/eef 1..4' in steps['description']
    p=packet(1);p['task_started']=True;limits={**review.DEFAULT_LIMITS,'correction_max_steps':4}
    clipped=review.validate_teacher_response(answer(p,'progressing','eef',5),p,limits)
    assert clipped['steps']==4 and clipped['requested_steps']==5
    assert review.validate_teacher_response(answer(p,'progressing','eef',4),p,limits)['steps']==4


@pytest.mark.parametrize('mode',['student','edit','eef','home'])
def test_positive_excess_is_capped_and_short_request_is_not_padded(mode):
    p=packet(1);p['task_started']=True
    limits={**review.DEFAULT_LIMITS,'correction_max_steps':4}
    a=answer(p,'failed',mode,100)
    d=review.validate_teacher_response(a,p,limits)
    assert d['steps']==(4 if mode in ['edit','eef'] else 32)
    short=review.validate_teacher_response(answer(p,'failed',mode,2),p,limits)
    assert short['steps']==2 and 'requested_steps' not in short
    with pytest.raises(ValueError,match='at least one'):review.validate_teacher_response(answer(p,'failed',mode,0),p,limits)

def test_student_prefix_cannot_exceed_available_candidate_rows():
    p=packet(1,rows=3);p['task_started']=True
    assert review.validate_teacher_response(answer(p,'progressing','student',10),p,review.DEFAULT_LIMITS)['steps']==3
