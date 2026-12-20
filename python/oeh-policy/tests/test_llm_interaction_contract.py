"""Initial-context delivery uses the maintained document, including prestarted transports."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oeh_policy.llm_contract import interaction_contract
from oeh_policy.teacher import TeacherBrain, runtime_prompt


def runtime(tmp_path, bounded=False, budget=False):
    teacher={'api':'codex_app_server','model':'fixture','reasoning_effort':'low'}
    if bounded:teacher['input_context']={'profile':'bounded-v1'}
    review={'teacher':teacher}
    if budget:review['llm_token_budget']={'limit':7000000}
    return SimpleNamespace(cfg={'mode':'review-stmem','review':review},
        contract=SimpleNamespace(benchmark='robodojo',review_cameras=('head','left','right')),
        method=SimpleNamespace(arms=('left','right'),gripper=True),output=tmp_path,episode_id='episode')


@pytest.mark.parametrize('bounded',[False,True])
@pytest.mark.parametrize('budget',[False,True])
@pytest.mark.parametrize('semmem',[None,'base-policy','hierarchical-policy'])
def test_every_memory_prompt_includes_exact_canonical_contract_once(tmp_path,bounded,budget,semmem):
    current=runtime(tmp_path,bounded,budget)
    if semmem:current.cfg['semmem']={'policy':semmem}
    prompt=runtime_prompt(current)
    contract=interaction_contract(task_tree=semmem=='hierarchical-policy')
    assert prompt.count(contract)==1
    assert 'The conversation is your only memory' not in prompt
    assert 'you MUST supply both label and description through memory_update' in prompt
    assert 'No helper LLM performs discovery, annotation, OCR, confirmation or ReID' in prompt
    assert 'Memory cannot initiate calls' in prompt
    assert 'Adjunct responses arrive next model context: memory_update_response, memory_query_response' in prompt


@pytest.mark.parametrize('bounded',[False,True])
@pytest.mark.parametrize('budget',[False,True])
@pytest.mark.parametrize('policy',[None,'base-policy','hierarchical-policy'])
@pytest.mark.parametrize('mode,idle_wait,endpoint_feedback', [
    ('review-stmem', False, False), ('planner', False, False), ('planner', True, False),
    ('planner', False, True), ('planner', True, True)])
def test_prestarted_client_gets_final_initial_thread_instructions(
        tmp_path,bounded,budget,policy,mode,idle_wait,endpoint_feedback):
    from oeh_policy.codex_teacher import CodexClient
    current=runtime(tmp_path,bounded,budget)
    current.cfg['mode'] = mode
    if idle_wait:
        current.cfg['review']['idle_wait'] = {'protocol': 'oeh.planner-wait.v1', 'poll_seconds': 20}
    if endpoint_feedback:
        current.cfg['review']['executed_endpoint_feedback'] = True
    if policy:current.cfg['semmem']={'policy':policy}
    client=CodexClient.__new__(CodexClient)
    client.prompt='stale warm-up prompt';client.thread_id=None
    client.cfg=current.cfg['review']['teacher'];client.workdir=tmp_path
    calls=[]
    client.server=SimpleNamespace(request=lambda method,params,timeout:(
        calls.append((method,params)) or {'thread':{'id':'first','path':'fixture-rollout'},'model':'fixture','reasoningEffort':'low'}))
    brain=TeacherBrain(current,client=client)
    client._open_thread()
    assert calls[0][0]=='thread/start'
    actual=calls[0][1]['baseInstructions']
    assert actual==brain.prompt==(tmp_path/'teacher/prompt.md').read_text()
    assert interaction_contract(task_tree=policy=='hierarchical-policy', planner=mode=='planner') in actual
    assert 'stale warm-up prompt' not in actual and 'The conversation is your only memory' not in actual
    assert ('Native idle polling is enabled' in actual) is idle_wait
    assert ('Executed endpoint feedback is enabled.' in actual) is endpoint_feedback
    assert actual.count('Executed endpoint feedback is enabled.') == int(endpoint_feedback)
    assert json.loads((tmp_path/'teacher/tool.json').read_text())['parameters']['properties']['memory_update']
    if mode == 'planner':
        assert 'after_action=[]' in actual and 'command_steps_to_target' in actual
        assert brain.tool['parameters']['properties']['after_action']


def test_existing_thread_with_stale_instructions_cannot_be_silently_reused(tmp_path):
    current=runtime(tmp_path)
    client=SimpleNamespace(prompt='old protocol',thread_id='already-started')
    with pytest.raises(ValueError,match='different instructions'):TeacherBrain(current,client=client)


def test_interaction_document_is_a_packaged_asset():
    import tomllib
    config=tomllib.loads((Path(__file__).parents[1]/'pyproject.toml').read_text())
    assert '*.md' in config['tool']['setuptools']['package-data']['oeh_policy']


def test_initial_context_states_the_effective_native_step_allowance(tmp_path):
    from oeh_policy.llm_budget import resolve
    current=runtime(tmp_path)
    current.cfg['review']['llm_token_budget']=resolve({'limit':7000000,'reference_steps':700},400)
    prompt=runtime_prompt(current)
    assert '4000000 input+output tokens for 400 allowed native steps' in prompt
    assert '7000000 tokens / 700 steps' in prompt


@pytest.mark.parametrize('benchmark',['robodojo','robotwin','libero','libero_plus','libero_pro',
                                    'robocasa_gr1','robocasa365','vlabench','ebench'])
def test_original_sources_are_memory_neutral_and_policy_composition_is_explicit(benchmark):
    from oeh_policy.teacher import prompt_files, prompt_text
    from oeh_policy.memory_prompt import fixed_description
    for path in prompt_files(benchmark).values():
        assert 'The conversation is your only memory' not in path.read_text(encoding='utf-8')
    zero=prompt_text(benchmark=benchmark)
    assert fixed_description('zero-policy') in zero
    for policy in ('stmem','base-policy','hierarchical-policy'):
        enabled=prompt_text(benchmark=benchmark,memory_policy=policy)
        assert all(part in enabled for part in fixed_description(policy).split('\n\n'))
        assert 'The conversation is your only memory' not in enabled


@pytest.mark.parametrize('bounded',[False,True])
@pytest.mark.parametrize('budget',[False,True])
def test_nonmemory_retains_zero_policy_execution_prompt(tmp_path,bounded,budget):
    from oeh_policy.teacher import execution_contract_prompt,prompt_text
    current=runtime(tmp_path,bounded,budget)
    current.cfg['mode']='review'
    # Mode review is R08's prompt as it was: no terminal contract and no execution contract (test_review_baseline.py).
    assert runtime_prompt(current)==prompt_text(review=True)
    assert execution_contract_prompt(prompt_text(),current)!=prompt_text(review=True)
    assert 'The conversation is your only memory' in runtime_prompt(current)
    assert interaction_contract() not in runtime_prompt(current)


@pytest.mark.parametrize('mode', ['review-stmem', 'planner'])
@pytest.mark.parametrize('bounded', [False, True])
def test_robodojo_home_requirement_precedes_planning_even_without_task_context(tmp_path, mode, bounded):
    from oeh_policy.teacher import prompt_identity, task_context
    current = runtime(tmp_path, bounded=bounded)
    current.cfg['mode'] = mode
    prompt = runtime_prompt(current)
    terminal = (Path(__file__).parents[1] / 'oeh_policy/teacher/terminal_contract.md').read_text().strip()
    assert prompt.startswith(terminal + '\n\n')
    assert prompt.count(terminal) == 1
    assert 'before planning subtasks' in terminal.lower()
    assert 'for every RoboDojo task' in terminal
    assert task_context('deposit_coin') is None  # no note is invented to make the instruction appear
    assert task_context('make_kong')['requires_arm_return'] is True
    assert 'terminal_contract.md' in prompt_identity()['files']
    assert '~0.15' not in terminal and '20 degrees' not in terminal
