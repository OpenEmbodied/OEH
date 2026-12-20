"""No provider or simulator: primary annotations and orthogonal local operations."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import validate

from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_updates import apply_update
from oeh_policy.context.memory_routes import adjuncts
from oeh_policy.stmem_runtime import tool
from oeh_policy.review import tool_spec
from test_stmem_first_entity import observation


def setup_memory(tmp_path):
    memory=SpatialMemory(tmp_path,require_confirmation=True,foundation_only=True)
    eid=memory.update([observation()],0.)[0]
    oid=memory.entities[eid]['state']['evidence']
    update={'update_id':'primary:1','annotations':[{'entity_id':eid,'observation_id':oid,
        'label':'blue block','description':'Blue object seen in the head image.','completeness':'complete'}]}
    return memory,eid,update


def test_primary_annotations_are_provenanced_idempotent_and_do_not_rewrite_geometry(tmp_path):
    memory,eid,update=setup_memory(tmp_path)
    raw=copy.deepcopy(memory.entities[eid]['state'])
    result=apply_update(memory,update,.1,'main-call-1')
    assert result['items'][0]['status']=='stored'
    current=memory.query('current',eid,now=.1)
    assert current['label']=='blue block' and current['description'].startswith('Blue object')
    assert current['semantic_annotation']['source']['call_id']=='main-call-1'
    assert current['semantic_annotation']['source']['observed_at']==0.
    assert current['semantic_annotation']['source']['known_at']==.1
    assert current['last_complete'] is None and current['box']['R'] is None
    assert 'predicted_center' not in current and current['motion']=='unknown'
    assert current['model_dimensions'] is None
    assert memory.entities[eid]['state']==raw
    assert apply_update(memory,update,.2,'retry')==result
    assert len(memory.entities[eid]['semantic_annotation_history'])==1
    altered=copy.deepcopy(update);altered['annotations'][0]['label']='red'
    with pytest.raises(ValueError,match='update_id'):apply_update(memory,altered,.2,'retry')
    summary=json.loads((tmp_path/'entities'/eid/'entity.json').read_text())
    assert summary['semantic_annotation']['verified'] is False


def test_bad_evidence_and_numeric_pose_injection_are_rejected(tmp_path):
    memory,eid,update=setup_memory(tmp_path)
    update['annotations'][0]['observation_id']='another-object-evidence'
    result=apply_update(memory,update,.1,'c')
    assert result['items'][0]['status']=='unknown_evidence'
    assert memory.query('current',eid)['description']==''
    update['update_id']='second';update['annotations'][0]['box']={'center':[1,2,3]}
    with pytest.raises(ValueError,match='fields'):apply_update(memory,update,.1,'c')


def test_update_multiple_entities_and_partial_evidence(tmp_path):
    memory,eid,update=setup_memory(tmp_path)
    second=observation(.1,x=.3,pixel_x=200)
    ids=memory.update([observation(.1),second],.1)
    other=next(i for i in ids if i and i!=eid)
    current=memory.query('current',eid)
    update['annotations'][0]['observation_id']=current['evidence']
    update['annotations'].append({**update['annotations'][0],'entity_id':other,
        'observation_id':memory.query('current',other)['evidence']})
    assert [i['status'] for i in apply_update(memory,update,.1,'c')['items']]==['stored','stored']


@pytest.mark.asyncio
async def test_aux_errors_do_not_reject_action_and_results_are_queued(tmp_path):
    calls=[]
    async def query(value,now):
        calls.append(value)
        return {'status':'ok','spatial_context':{'entities':[]},'_image_items':[{'type':'fixture-image'}]}
    brain=SimpleNamespace(runtime=SimpleNamespace(stmem=SimpleNamespace(
        update=AsyncMock(side_effect=ValueError('bad evidence')),query=query),
        cfg={'stmem':{'max_query_calls':4}},emit=lambda *args:None))
    envelope={'action':{'mode':'student'},'memory_update':{'bad':'input'},
        'memory_query':[{'query_id':'q1','query':{'kind':'memory_query','operation':'snapshot'}}]}
    original=copy.deepcopy(envelope['action'])
    await adjuncts(brain,envelope,{'sim_time_s':1.},'main')
    assert envelope['action']==original and len(calls)==1
    assert brain.memory_replies[0][0]['memory_update_response']['status']=='update_failed'
    response,images=brain.memory_replies[1]
    assert response['memory_query_response']['query_id']=='q1'
    assert 'spatial_context' not in response['memory_query_response']['result']
    assert images==[{'type':'fixture-image'}]


def test_strict_schema_accepts_action_plus_adjunct_and_standalone():
    original=tool_spec();schema=tool(original)['parameters']
    # Query-only input does not need to manufacture a robot action or assessment.
    validate({'action':None,'stmem_working_set':None,'memory_update':None,
        'memory_query':[{'query_id':'q1','query':{'kind':'memory_query','operation':'current','entity_id':'e','fields':[],
            'include_images':False,'image_kind':'bbox','image_times':[],'max_images':1,'image_offset':0}}]},schema)


@pytest.mark.asyncio
@pytest.mark.parametrize('standalone',[False,True])
async def test_teacher_routes_auxiliary_and_robot_actions_without_extra_execution(tmp_path,standalone):
    from oeh_policy.teacher import TeacherBrain
    from test_review_mode import assessment
    brain=TeacherBrain.__new__(TeacherBrain)
    packet={'request_id':'r','decision':1,'sim_time_s':1.,'student_proposal':{'rows':3},
        'spatial_context':{'entities':[]}}
    action={'request_id':'r','mode':'student','steps':2,'reason':'Continue the observed approach.',
        'assessment':assessment()}
    envelope={'action':None if standalone else action,'stmem_working_set':None,
        'memory_update':{'update_id':'u','annotations':[]},
        'memory_query':[{'query_id':'q','query':{'kind':'memory_query','operation':'snapshot'}}]}
    worker=SimpleNamespace(last_context={'entities':[]},update=AsyncMock(return_value={'status':'stored'}),
        read_snapshot=AsyncMock(return_value={'status':'ok','snapshot':{'entities':[]}}),
        read_scene_frame=AsyncMock(return_value={'status':'metadata_only','snapshot':None,
            'availability':{'status':'available'}}),
        query=AsyncMock(return_value={'status':'ok'}))
    closed={'value':False}
    brain.runtime=SimpleNamespace(output=tmp_path, review=SimpleNamespace(closed=lambda _:closed['value']),stmem=worker,
        cfg={'stmem':{'max_query_calls':4}},emit=lambda *args:None,
        method=SimpleNamespace(limits={'student_max_steps':3,'correction_max_steps':3,'home_max_steps':3}),
        final_home_steps=0,review_guard_refusal=lambda *args:None)
    from oeh_policy.memory.episode_memory import EpisodeMemory
    brain.runtime.memory=EpisodeMemory(tmp_path/'memory')
    brain.runtime.memory.observe(packet,{})
    brain.cfg={};brain.views=3;brain.invalid=0;brain.calls=0;brain.arms=('left','right');brain.gripper=True
    brain.conversation=SimpleNamespace(add_packet=lambda *args:None,add_error=lambda *args:None)
    answers=[{'call_id':'main-1','arguments':json.dumps(envelope)}]
    if standalone:answers.append({'call_id':'main-2','arguments':json.dumps({'action':action})})
    brain._call=AsyncMock(side_effect=answers)
    async def propose(*args):closed['value']=True
    brain._propose=AsyncMock(side_effect=propose)
    await brain._decide(None,packet,[])
    assert brain._propose.await_count==1
    assert brain._propose.call_args.args[2]['steps']==2
    assert brain._call.await_count==(2 if standalone else 1)
    assert worker.query.await_count==worker.update.await_count==1
    assert brain.invalid==0
    worker.read_scene_frame.assert_awaited_once_with(frame_id=None, now=1., metadata_only=True)
    assert len(brain.memory_replies)==2


@pytest.mark.asyncio
async def test_bad_query_batch_is_local_error_and_does_not_request_provider():
    brain=SimpleNamespace(runtime=SimpleNamespace(stmem=object(),cfg={},emit=lambda *args:None))
    await adjuncts(brain,{'memory_query':'invalid'},{'sim_time_s':0.},'c')
    assert brain.memory_replies[0][0]['memory_query_response']['status']=='invalid_query_batch'


@pytest.mark.asyncio
async def test_worker_config_excludes_shared_teacher_credentials_and_helper_config(tmp_path,monkeypatch):
    import asyncio
    from oeh_policy.stmem_runtime import SpatialWorkerClient
    worker=SpatialWorkerClient.__new__(SpatialWorkerClient)
    worker.directory=tmp_path
    worker.cfg={'python':'unused','startup_seconds':1.,'camera':'cam_head','perception_seconds':20.,
        'semantic':{'model':'must-not-forward','credential_file':'do-not-read'},'semmem':{'reading_model':'unused'}}
    from oeh_policy.configuration import StmemConfiguration
    worker.configuration=StmemConfiguration(worker.cfg)
    worker.cfg=worker.configuration.for_owner('perception')
    worker.runtime=SimpleNamespace(emit=lambda *args:None,cfg={'review':{'teacher':{'credential_file':'do-not-read'}}})
    stream=SimpleNamespace(readline=AsyncMock(return_value=b'{"ready":true}\n'))
    process=SimpleNamespace(stdout=stream)
    factory=AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio,'create_subprocess_exec',factory)
    await worker.start()
    saved=json.loads((tmp_path/'worker.json').read_text())
    assert 'semantic' not in saved and 'semmem' not in saved
    assert 'credential' not in json.dumps(saved)
    assert factory.await_count==1
    worker.stderr.close()


def test_bounded_and_regular_prompts_both_explain_primary_only_updates():
    from oeh_policy.teacher import runtime_prompt
    from oeh_policy.input_context import PROMPT
    runtime=SimpleNamespace(cfg={'mode':'review-stmem','review':{}},contract=SimpleNamespace(benchmark='robodojo'))
    for prompt in (PROMPT,runtime_prompt(runtime)):
        assert 'No helper LLM performs discovery' in prompt and 'memory_update_response' in prompt
        assert 'action=null' in prompt and 'last_complete' in prompt
