"""D6: original task policy and conversation, with all added memory disabled."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from jsonschema import validate, ValidationError

from oeh_policy.runtime import Runtime
from oeh_policy.teacher import TeacherBrain, runtime_prompt, runtime_tool, prompt_text
from oeh_policy.contracts import validate_config
from oeh_policy.memory.memory_prompt import policy_for
from test_task_tree_runtime import make_runtime, packet, action, RecordingClient, text_packages


def zero_runtime(tmp_path, **options):
    runtime=make_runtime(tmp_path,**options)
    runtime.cfg['mode']='review'
    runtime.cfg.pop('stmem');runtime.cfg.pop('semmem');runtime.stmem=None
    return runtime


def forbid_memory(monkeypatch):
    fail=Mock(side_effect=AssertionError('zero-policy reached a memory mechanism'))
    for module, name in [('oeh_policy.stmem_runtime','SpatialWorkerClient'),
        ('oeh_policy.memory.spatial_service','SpatialMemoryService'),
        ('oeh_policy.stmem_perception','PerceptionWorker'),('oeh_policy.stmem_perception','DA3SAM3'),
        ('oeh_policy.memory.task_tree_runtime','ensure_tree'),('oeh_policy.memory.task_tree_runtime','validate_binding'),
        ('oeh_policy.memory.semmem_lifecycle','close_episode'),('oeh_policy.context_controller','SpatialEvents'),
        ('oeh_policy.memory.memory_prompt','fixed_description')]:
        monkeypatch.setattr(module+'.'+name,fail)
    return fail


@pytest.mark.asyncio
async def test_zero_runtime_never_allocates_or_updates_memory(config,backend,tmp_path,observation,monkeypatch):
    fail=forbid_memory(monkeypatch)
    template=json.loads((Path(__file__).parents[1]/'examples/openwam-review.template.json').read_text())
    kernel=tmp_path/'kernel';kernel.write_text('fixture')
    config.update(mode='review',review=template['review'],kernel=str(kernel))
    runtime=Runtime(validate_config(config),backend)
    assert runtime.memory_api is None
    runtime.client=SimpleNamespace(call=AsyncMock())
    assert runtime.stmem is None and not hasattr(runtime,'memory_clock')
    await runtime.update_obs(observation)
    assert len(backend.updates)==1 and 'instruction' in runtime.observation
    runtime.review.candidate=[runtime.observation['state']]
    runtime.review.candidate_id='candidate';runtime.review.observation_id='obs'
    await runtime._review_wake('request',None)
    assert 'spatial_context' not in runtime.review.packet
    assert 'scene_frame' not in runtime.review.packet
    assert not hasattr(runtime,'task_tree') or runtime.task_tree is None
    fail.assert_not_called()
    assert not any(p.name in {'stmem','semmem','memory-clock.json','frames.jsonl'} for p in runtime.output.rglob('*'))


@pytest.mark.parametrize('bounded',[False,True])
@pytest.mark.parametrize('budget',[False,True])
@pytest.mark.asyncio
async def test_zero_actual_prompt_tools_and_conversation_preserve_baseline(tmp_path,monkeypatch,bounded,budget):
    fail=forbid_memory(monkeypatch)
    # Fixture estimator avoids a network tokenizer fetch; this tests routing, not token accuracy.
    monkeypatch.setattr('oeh_policy.input_context.text_tokens',lambda value:100)
    runtime=zero_runtime(tmp_path,bounded=bounded,budget=budget)
    client=RecordingClient();brain=TeacherBrain(runtime,client=client)
    assert policy_for(runtime.cfg)=='zero-policy'
    assert brain.context_controller.policy=='zero-policy'
    assert not hasattr(brain.context_controller,'spatial_events') and brain.working_set is None
    # Review mode sends the gen72 Review's prompt exactly, with no execution contract (18a4d4d73).
    assert brain.prompt==prompt_text(None,'robodojo',review=True)
    assert 'The conversation is your only memory' in brain.prompt
    for term in ('memory_update','semmem_update','EventQueue','start_time_s'):
        assert term not in brain.prompt and term not in json.dumps(brain.tool)
    p=packet();p.pop('spatial_context');p['decision']=0
    conversation=brain.conversation
    for _ in range(2):
        await brain.context_controller.add_observation(brain,p,[])
        await brain._call(p)
    assert brain.conversation is conversation
    bodies=client.bodies
    assert len(bodies)==2
    assert len([v for v in text_packages(bodies[-1]) if 'request_id' in v])==2
    assert not any('semantic_context' in v or 'stmem_notification' in v for v in text_packages(bodies[-1]))
    fail.assert_not_called()


@pytest.mark.parametrize('bounded',[False,True])
@pytest.mark.parametrize('budget',[False,True])
def test_prestarted_zero_codex_gets_original_prompt_and_execution_schema(tmp_path,monkeypatch,bounded,budget):
    from oeh_policy.codex_teacher import CodexClient
    fail=forbid_memory(monkeypatch)
    runtime=zero_runtime(tmp_path,bounded=bounded,budget=budget,api='codex_app_server')
    client=CodexClient.__new__(CodexClient);client.prompt='warmup';client.thread_id=None
    client.cfg=runtime.cfg['review']['teacher'];client.workdir=tmp_path
    calls=[]
    client.server=SimpleNamespace(request=lambda method,params,timeout:(calls.append((method,params)) or {'thread':{'id':'first','path':'fixture'},'model':'fixture','reasoningEffort':'low'}))
    brain=TeacherBrain(runtime,client=client);client._open_thread()
    assert calls[0][1]['baseInstructions']==brain.prompt==runtime_prompt(runtime)
    assert 'memory_query' not in (tmp_path/'teacher/tool.json').read_text()
    fail.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('extra',[{'memory_query':[]},{'memory_update':None},{'semmem_update':None},{'stmem_working_set':None},{'task_binding':None},{'action':None}])
async def test_zero_rejects_memory_auxiliary_surface_then_executes_original_action(tmp_path,monkeypatch,extra):
    fail=forbid_memory(monkeypatch)
    runtime=zero_runtime(tmp_path);brain=TeacherBrain(runtime,client=RecordingClient())
    valid=action();invalid={**valid,**extra}
    with pytest.raises(ValidationError):validate(invalid,runtime_tool(runtime)['parameters'])
    brain._call=AsyncMock(side_effect=[{'arguments':json.dumps(invalid)},{'arguments':json.dumps(valid)}])
    async def propose(*args):runtime.review.closed=lambda _:True
    brain._propose=AsyncMock(side_effect=propose)
    p=packet();p.pop('spatial_context')
    await brain._decide(None,p,[])
    assert brain.invalid==1 and brain._propose.await_count==1
    fail.assert_not_called()


@pytest.mark.asyncio
async def test_zero_close_has_no_memory_lifecycle_side_effects(tmp_path,monkeypatch):
    from test_memory_views_and_lifecycle import close_runtime
    fail=forbid_memory(monkeypatch)
    runtime=close_runtime(tmp_path,None);runtime.cfg={'mode':'review'};runtime.stmem=None
    await Runtime.close(runtime,'episode_closed')
    assert (tmp_path/'seal.json').exists() and not (tmp_path/'semmem').exists()
    fail.assert_not_called()
