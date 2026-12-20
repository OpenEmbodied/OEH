"""Provider-visible tool calls must obey the actual query contract, including historical image paging."""
import asyncio
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from jsonschema import Draft202012Validator
from PIL import Image
from oeh_policy.stmem_queries import query_memory,query_schemas,validate_query,QueryInputError
from oeh_policy.stmem_runtime import SpatialWorkerClient
from test_stmem_queries import memory_with_images
from test_stmem_events import confirmed
from test_stmem_confirmation import obs


def full_query(op,**overrides):
    values={'kind':'memory_query','operation':op,'entity_id':'entity','label':'card','fields':[],
        'include_images':True,'image_kind':'bbox','image_times':[],'image_offset':0,'max_images':32,
        'start':0.,'end':1.,'offset':0,'limit':16}
    schema=next(s for s in query_schemas() if s['properties']['operation']['enum']==[op])
    return {k:overrides.get(k,values[k]) for k in schema['properties']}


def test_all_generated_operation_schemas_reach_handler(tmp_path):
    m,eid=memory_with_images(tmp_path)
    for op in ['snapshot','resolve','current','at','trajectory']:
        schema=next(s for s in query_schemas() if s['properties']['operation']['enum']==[op])
        q=full_query(op,entity_id=eid)
        Draft202012Validator.check_schema(schema);Draft202012Validator(schema).validate(q);validate_query(q)
        result=query_memory(m,**{k:v for k,v in q.items() if k!='kind'},now=1.)
        assert result['query_schema']=='oeh.stmem.query.v4'
    for op in ['current','at','trajectory']:
        q=full_query(op);q.pop('entity_id')
        with pytest.raises(QueryInputError):validate_query(q)
    for value in ['three buttons','']:
        q=full_query('resolve',label=value)
        if value:
            assert query_memory(m,**{k:v for k,v in q.items() if k!='kind'})['status']=='not_observed'
        else:
            with pytest.raises(QueryInputError):validate_query(q)
    with pytest.raises(QueryInputError):query_memory(m,'resolve',text='three buttons',max_images=3)
    q=full_query('resolve');q.update(include_images=True,max_images=3)
    assert list(Draft202012Validator(query_schemas()[1]).iter_errors(q))
    with pytest.raises(QueryInputError):validate_query(q)


def test_exact_label_resolve_is_read_only_and_never_fetches_images(tmp_path):
    m,eid=memory_with_images(tmp_path);before=copy.deepcopy(m.entities)
    x=query_memory(m,'resolve',label='card')
    assert x['best']['entity_id']==eid and 'images' not in x
    assert query_memory(m,'resolve',label='two cards')['status']=='not_observed'
    assert m.entities==before


def test_more_than_two_times_and_image_paging_never_uses_future_frame(tmp_path):
    m,eid=memory_with_images(tmp_path)
    first=query_memory(m,'current',entity_id=eid,include_images=True,image_times=[0.,.5,1.],max_images=2)
    assert [r['observed_time'] for r in first['images']]==[0.,0.]
    assert not first['missing_images'] and first['next_image_offset']==2
    with pytest.raises(QueryInputError):query_memory(m,'current',entity_id=eid,image_times=[-.1])
    last=query_memory(m,'current',entity_id=eid,include_images=True,image_times=[0.,.5,1.],max_images=2,image_offset=2)
    assert last['images'][0]['observed_time']==1. and last['next_image_offset'] is None
    all_times=query_memory(m,'current',entity_id=eid,include_images=True,image_times=[0.,.5,1.],max_images=32)
    assert len(all_times['_image_items'])==3
    assert all(i['observed_time']<=i['requested_time'] for i in all_times['images'])
    limited=query_memory(m,'current',entity_id=eid,now=.5,include_images=True,image_times=[1.],max_images=32)
    assert limited['images'][0]['observed_time']==0.
    trajectory=query_memory(m,'trajectory',entity_id=eid,start=0.,end=1.,include_images=True,max_images=32)
    assert [i['observed_time'] for i in trajectory['images']]==[0.,1.]
    assert max(max(i['size']) for i in all_times['images'])<=32


def test_same_capture_tentative_union_is_persisted_and_queryable_after_merge(tmp_path):
    m,eid=confirmed(tmp_path)
    for x,color in [(20,'red'),(50,'blue')]:
        part=obs(tmp_path,.2,completeness='partial');part['bbox_2d']=[x,20,x+20,50]
        path=tmp_path/f'part-{x}.png';Image.new('RGB',(20,30),color).save(path);part['bbox_crop_path']=str(path)
        m.update([part],.2,sample_index=2)
    active=query_memory(m,'at',entity_id=eid,start=.2,include_images=True)
    assert active['images'][0]['bbox_2d']==[20,20,70,50]
    assert len(active['images'][0]['source_observation_ids'])==2
    assert active['images'][0]['observed_time']==.2
    m.update([obs(tmp_path,.3)],.3)
    tracks=m.entities[eid]['tracking_observations'];assert len(tracks)==1
    assert tracks[0]['bbox_2d']==[20,20,70,50] and tracks[0]['status']=='deleted'
    archived=query_memory(m,'at',entity_id=eid,start=.2,include_images=True)
    assert archived['images'][0]['bbox_2d']==[20,20,70,50]
    history=query_memory(m,'trajectory',entity_id=eid,start=.1,end=.3,include_images=True,max_images=32)
    assert [i['observed_time'] for i in history['images']]==[.1,.2,.3]
    crop=m.directory/archived['images'][0]['artifact']
    with Image.open(crop) as image:
        assert image.mode=='RGBA' and image.getextrema()[3][0]==0 # unobserved gap stays transparent
    complete=query_memory(m,'current',entity_id=eid,now=.2,include_images=True,image_kind='last_complete_bbox')
    assert complete['images'][0]['observed_time']==.1


def test_tentative_captures_at_different_times_are_never_stitched(tmp_path):
    m,eid=confirmed(tmp_path)
    for t,x in [(.2,20),(.25,50)]:
        part=obs(tmp_path,t,completeness='partial');part['bbox_2d']=[x,20,x+20,50];m.update([part],t)
    m.update([obs(tmp_path,.3)],.3)
    assert len(m.entities[eid]['tracking_observations'])==2
    r=query_memory(m,'current',entity_id=eid,include_images=True,image_times=[.2,.25],max_images=32)
    assert [i['bbox_2d'] for i in r['images']]==[[20,20,40,50],[50,20,70,50]]


@pytest.mark.asyncio
async def test_invalid_query_is_local_and_memory_storage_error_is_distinct():
    obj=SpatialWorkerClient.__new__(SpatialWorkerClient);obj.request=AsyncMock()
    r=await obj.query({'kind':'memory_query','operation':'resolve','text':'three buttons','max_images':3},0.)
    assert r['status']=='invalid_query' and r['no_execution'];obj.request.assert_not_awaited()
    from types import SimpleNamespace
    from unittest.mock import Mock
    obj.memory_service=SimpleNamespace(query=Mock(side_effect=OSError('storage failure')))
    r=await obj.query(full_query('current'),0.)
    assert r['status']=='memory_unavailable' and r['error_type']=='OSError' and r['retryable']


def test_bounded_prompt_matches_entity_and_image_query_contract():
    from oeh_policy.input_context import PROMPT
    assert 'max_images<=2' not in PROMPT and 'resolve by text' not in PROMPT
    assert 'exact published entity_id' in PROMPT
    assert 'resolve(label=one exact published label/alias)' in PROMPT
    assert 'max_images 1..32' in PROMPT and 'next_image_offset' in PROMPT
