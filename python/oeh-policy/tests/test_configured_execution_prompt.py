"""Configured bounds agree with actual methods without rewriting task/native text."""
import copy
import hashlib
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from oeh_policy.context.context_controller import initial_prompt
from oeh_policy.context.state_context import model_context
from oeh_policy.review import ReviewMethod, validate_limits
from oeh_policy.review_guard import ReviewGuard
from oeh_policy.teacher import execution_contract_prompt, runtime_limits, prompt_text, TeacherBrain

PROFILES={'default':{'correction_max_steps':4},
    'expanded':{'correction_max_steps':8,'correction_max_translation_m':.08,'correction_max_rotation_rad':.5,
        'row_max_translation_m':.015,'row_max_rotation_rad':.06},
    'tight':{'correction_max_steps':3,'correction_max_translation_m':.03,'correction_max_rotation_rad':.2,
        'row_max_translation_m':.01,'row_max_rotation_rad':.04}}
CASES=list(product(('review-stmem','planner'),(False,True),(False,True)))  # mode review has R08's own prompt: test_review_baseline.py
# Versioned golden: the original pre-guidance fixture stays immutable. Its exact
# projection after removing only the reviewed addition is retained in the
# terminal-planning experiment's prompt-delta proof.
BASELINE=json.loads((Path(__file__).parent/'fixtures/configured-execution-all-task-home-sha256.json').read_text())


def runtime(mode='review-stmem',bounded=False,budget=False,profile='default'):
    cfg={'mode':mode,'review':{'limits':copy.deepcopy(PROFILES[profile]),'teacher':{}},
        'action_limits':{'frame':'env_relative_world','quaternion':'wxyz',
            'left_xyz_bounds':[[-1.,1.]]*3,'right_xyz_bounds':[[-1.,1.]]*3}}
    if bounded:cfg['review']['teacher']['input_context']={'profile':'bounded-v1','enforce_budget':True}
    if budget:cfg['review']['llm_token_budget']={'limit':5000000}
    return SimpleNamespace(cfg=cfg,method=ReviewMethod(cfg),contract=SimpleNamespace(benchmark='robodojo'),
        episode_id='synthetic-configured-prompt',final_home_steps=None)


@pytest.mark.parametrize('mode,bounded,budget',CASES)
@pytest.mark.parametrize('profile',PROFILES)
def test_real_schedule_prompt_effective_limits_and_default_byte_parity(mode,bounded,budget,profile):
    r=runtime(mode,bounded,budget,profile);text=initial_prompt(r)
    assert 'oeh-review-limit:'not in text and 'configured-execution-limits:'not in text
    assert f"eef=1..{r.method.limits['correction_max_steps']}"in text
    if profile=='default':
        old=next(c for c in BASELINE['cases']if(c['mode'],c['bounded'],c['budget'])==(mode,bounded,budget))
        assert hashlib.sha256(text.encode()).hexdigest()==old['sha256']
        assert len(text.encode())==old['utf8_bytes']
    uses_skill=mode=='review'or(mode=='review-stmem'and(not bounded or budget))
    if uses_skill:
        target,row={'default':('5 cm/0.35 rad','2 cm/0.1 rad'),
            'expanded':('8 cm/0.5 rad','1.5 cm/0.06 rad'),'tight':('3 cm/0.2 rad','1 cm/0.04 rad')}[profile]
        assert 'within '+target+' of measured poses'in text
        assert 'Each row moves at most '+row+';'in text
    if mode!='review':
        view=model_context(r,{'instruction':'synthetic','task_spec':None},machine_state=None)
        assert view['constraints']['mode_limits']==runtime_limits(r)==r.method.limits


def test_method_effective_limits_override_stale_configuration_and_partial_fixture_falls_back():
    r=runtime(profile='expanded');r.cfg['review']['limits']={'correction_max_steps':1,'correction_max_translation_m':.01}
    result=execution_contract_prompt(prompt_text(),r)
    assert 'eef=1..8'in result and 'within 8 cm/0.5 rad'in result
    r.method=SimpleNamespace(limits={'correction_max_steps':3})
    assert runtime_limits(r)['correction_max_steps']==3 and runtime_limits(r)['correction_max_translation_m']==.01
    r.method=None
    assert runtime_limits(r)['correction_max_steps']==1


def test_custom_explicit_fragments_render_without_touching_unmarked_task_or_native_numbers(tmp_path,monkeypatch):
    import oeh_policy.teacher as teacher
    marker='<!-- oeh-review-limit:target:start -->5 cm/0.35 rad<!-- oeh-review-limit:target:end -->'
    (tmp_path/'SKILL.md').write_text('Task fixture must keep literal 5 cm/0.35 rad. Harness '+marker+'.')
    (tmp_path/'gate_prompt.md').write_text('Custom gate has native2 cm/0.1 rad.')
    (tmp_path/'teacher_context.md').write_text('Native robot limit 5 cm/0.35 rad is unmarked.')
    monkeypatch.setattr(teacher,'PROMPT_DIR',tmp_path)
    text=execution_contract_prompt(teacher.prompt_text(),runtime(profile='expanded'))
    assert 'Harness 8 cm/0.5 rad.'in text
    assert 'Task fixture must keep literal 5 cm/0.35 rad.'in text
    assert 'Native robot limit 5 cm/0.35 rad is unmarked.'in text
    assert 'native2 cm/0.1 rad.'in text


@pytest.mark.parametrize('fragment',[
    '<!-- oeh-review-limit:unknown:start -->x<!-- oeh-review-limit:unknown:end -->',
    '<!-- oeh-review-limit:target:start -->missing end',
    '<!-- oeh-review-limit:target:start -->x<!-- oeh-review-limit:row:end -->'])
def test_unknown_or_incomplete_declared_fragment_fails_preparation(fragment):
    with pytest.raises(ValueError,match='execution-limit prompt fragment'):
        execution_contract_prompt(fragment,runtime())


def test_unmarked_custom_content_is_not_rewritten_and_decimal_limits_keep_precision():
    r=runtime(profile='expanded');custom='Task/native:5 cm/0.35 rad,2 cm/0.1 rad.'
    assert execution_contract_prompt(custom,r).startswith(custom)
    r.method.limits.update(correction_max_translation_m=.0123456789,correction_max_rotation_rad=.123456789)
    marker='<!-- oeh-review-limit:target:start -->ignored<!-- oeh-review-limit:target:end -->'
    assert execution_contract_prompt(marker,r).startswith('1.23456789 cm/0.123456789 rad')


@pytest.mark.parametrize('profile',['expanded','tight'])
def test_rendered_bound_agrees_with_actual_row_generator(profile):
    r=runtime(profile=profile);state={side+'_ee_pose':np.array([0.,0.,.5,1.,0.,0.,0.])for side in('left','right')}
    state.update({side+'_ee_joint_state':np.array([1.])for side in('left','right')});r.method.seed(state)
    target={side:{'position':[0.,0.,.5],'quaternion_wxyz':[1.,0.,0.,0.],'gripper_closed':False}for side in('left','right')}
    target['left']['position'][0]=.04
    intent={'observation_id':'synthetic','candidate_id':'synthetic','mode':'eef',
        'steps':r.method.limits['correction_max_steps'],'reason':'synthetic configured bound','target':target}
    if profile=='tight':
        assert 'within 3 cm/0.2 rad'in initial_prompt(r)
        with pytest.raises(ValueError,match='translation limit'):r.method.rows(intent,None,state)
    else:
        assert 'within 8 cm/0.5 rad'in initial_prompt(r)
        rows=r.method.rows(intent,None,state);previous=state['left_ee_pose']
        for row in rows:
            assert np.linalg.norm(row['left_ee_pose'][:3]-previous[:3])<=.015+1e-7
            previous=row['left_ee_pose']


def test_optional_guard_references_numeric_current_state_without_old_rate_claim():
    note=ReviewGuard({'enforce':True,'even_eef':True},32).sentences['even_eef']
    assert 'configured translation/rotation limits'in note and 'short of the target'in note
    assert '2 cm'not in note and '0.1 rad'not in note
    r=runtime(profile='tight');view=model_context(r,{'instruction':'synthetic'},machine_state=None)
    assert view['constraints']['mode_limits']['row_max_translation_m']==.01
    assert view['constraints']['mode_limits']['row_max_rotation_rad']==.04


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget',[(False,False),(True,False),(False,True),(True,True)])
async def test_actual_staged_reset_reuses_rendered_prompt_without_marker_or_extra_model_call(tmp_path,bounded,budget):
    from test_task_tree_runtime import make_runtime,packet,seed_scene,ensure_tree,RecordingClient
    from test_stage_reset_policy import control,ready
    r=make_runtime(tmp_path,api='codex_app_server',bounded=bounded,budget=budget)
    r.cfg['review']['limits']=copy.deepcopy(PROFILES['expanded']);r.method.limits=validate_limits(PROFILES['expanded'])
    r.cfg['review']['teacher'].update(max_attempts=1,context_policy={'policy':'reset-policy','input_limit':50000,'soft_ratio':.01})
    p,_=seed_scene(r,packet(),count=3);ensure_tree(r,p)
    client=RecordingClient([{'codex':{'thread_id':'old'}},{'codex':{'thread_id':'old'},'output':[
        {'type':'function_call','name':'robodojo_execute','call_id':'call-2','arguments':json.dumps(control(p))}]},
        {'codex':{'thread_id':'new'}}]);client.reset_context=Mock()
    brain=TeacherBrain(r,client=client);prompt=brain.prompt;old=brain.conversation
    assert 'oeh-review-limit:'not in prompt
    if not bounded or budget:assert 'within 8 cm/0.5 rad'in prompt
    c,cid=await ready(brain,p);before_calls=brain.calls
    result=await c.dispatch_actions(brain,control(p),p,cid,{'count':0},4)
    assert result['control_handled']and brain.conversation is not old and brain.prompt==prompt
    seed=json.dumps(brain.conversation.body())
    assert brain.calls==before_calls and 'oeh-review-limit:'not in seed
    assert 'correction_max_translation_m'in seed and '0.08'in seed
    await brain._call(p)
    assert client.reset_context.call_count==1 and not c.awaiting_delivery


def test_actual_prestarted_codex_first_thread_gets_rendered_dynamic_instructions(tmp_path):
    from oeh_policy.codex_teacher import CodexClient
    from test_task_tree_runtime import make_runtime
    r=make_runtime(tmp_path,api='codex_app_server');r.cfg['review']['limits']=copy.deepcopy(PROFILES['expanded'])
    r.method.limits=validate_limits(PROFILES['expanded'])
    client=CodexClient.__new__(CodexClient);client.prompt='prewarm';client.thread_id=None
    client.cfg=r.cfg['review']['teacher'];client.workdir=tmp_path;calls=[]
    client.server=SimpleNamespace(request=lambda method,params,timeout:(calls.append((method,params))or
        {'thread':{'id':'new','path':'synthetic'},'model':client.cfg['model'],'reasoningEffort':'low'}))
    brain=TeacherBrain(r,client=client);client._open_thread()
    actual=calls[0][1]['baseInstructions']
    assert actual==brain.prompt and 'within 8 cm/0.5 rad'in actual and 'oeh-review-limit:'not in actual
