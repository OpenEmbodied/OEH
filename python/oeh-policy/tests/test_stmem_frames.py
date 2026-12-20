import base64
import io
import json
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
from oeh_policy.stmem_frames import SceneFrames, CAMERAS
from oeh_policy.stmem_queries import query_schemas,validate_query,QueryInputError


def test_scene_frames_preserve_originals_paginate_missing_and_respect_time(tmp_path):
    store=SceneFrames(tmp_path)
    vision={c:{'color':np.full((48,64,3),i*50,np.uint8)} for i,c in enumerate(CAMERAS)}
    first=store.capture(vision,sim_time=.04)
    store.capture({CAMERAS[0]:vision[CAMERAS[0]]},sim_time=.08)
    page=store.query(limit=2)
    assert len(page['images'])==2 and page['next_offset']==2
    assert all(i['size']==[16,12] and i['original_size']==[64,48] for i in page['images'])
    tail=store.query(offset=2,limit=4)
    assert len(tail['images'])==2 and len(tail['missing_images'])==2 and tail['next_offset'] is None
    hd=store.query(frame_ids=[first['frame_id']],k=1,limit=3)
    for item,encoded in zip(hd['images'],hd['_image_items']):
        pixels=np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded['image_url'].split(',')[1]))))
        assert np.array_equal(pixels,vision[item['camera']]['color'])
    assert store.query(times_s=[99])['missing_images']==[{'sim_time':99,'status':'missing'}]
    assert len(store.query(now=.04,limit=32)['images'])==3
    store.delivered(first['frame_id'],'call_1')
    assert json.loads((tmp_path/'deliveries.jsonl').read_text())['call_id']=='call_1'
    assert len(SceneFrames(tmp_path).frames)==2


def test_frames_byte_limit_does_not_silently_drop_image(tmp_path):
    store=SceneFrames(tmp_path)
    rgb=np.random.default_rng(42).integers(0,256,(100,100,3),dtype=np.uint8)
    store.capture({'cam_head':{'color':rgb}},sim_time=0)
    result=store.query(cameras=['cam_head'],k=1,max_bytes=1024)
    assert result['status']=='image_exceeds_budget' and result['next_offset']==0
    assert result['required_next_image_bytes']>1024 and not result['images']


def test_frame_schema_and_handler_agree():
    from jsonschema import Draft202012Validator
    q={'kind':'memory_query','operation':'frames','times_s':[1,2],'cameras':['cam_head'],
       'k':4,'offset':0,'limit':3,'max_bytes':1024}
    schema=next(s for s in query_schemas() if s['properties']['operation']['enum']==['frames'])
    Draft202012Validator(schema).validate(q);validate_query(q)
    with pytest.raises(QueryInputError):validate_query({**q,'times_s':[True]})


@pytest.mark.asyncio
async def test_runtime_archives_each_native_view_and_snapshot_uses_current_scene(tmp_path):
    import copy
    from unittest.mock import AsyncMock, Mock
    import asyncio
    from oeh_policy.stmem_runtime import SpatialWorkerClient
    client=SpatialWorkerClient.__new__(SpatialWorkerClient);client.geometry_store=None
    client.observation_lock = asyncio.Lock()
    client.cfg={'camera':'cam_head','perception_seconds':20}
    client.directory=tmp_path;client.scene_frames=SceneFrames(tmp_path/'scene_frames');client.latest_scene=None
    client.calibration={'cam_head':{'K':np.eye(3).tolist(),'world_from_camera':np.eye(4).tolist(),'frame_id':'world'}}
    client.last_context={'entities':[]}
    vision={c:{'color':np.full((48,64,3),i*50,np.uint8)} for i,c in enumerate(CAMERAS)}
    context={'entities':[{'entity_id':'e1','time':.04,'evidence':'obs1'}]}
    batch={'schema':'oeh.perception.observation_batch.v1','status':'ok','duration_s':0.}
    client.request=AsyncMock(return_value=batch)
    client.memory_service=SimpleNamespace(perception_priors=Mock(return_value={}),
        observe=Mock(return_value={**batch,'context':context}), context=Mock(return_value=context),
        query=Mock(return_value={'entities':[{'entity_id':'e1'}]}))
    events=[]
    client.runtime=SimpleNamespace(observation={'vision':vision},gate=SimpleNamespace(step=1),emit=lambda *x:events.append(x))
    await client.observe(.04)
    assert len(client.scene_frames.frames)==1 and events[0][0]=='scene_frame'
    assert client.scene_frames.entity_links[client.latest_scene['frame_id']][0]['entity_id']=='e1'
    client.request=AsyncMock(side_effect=AssertionError('memory query must not call perception'))
    snapshot=await client.query({'operation':'snapshot','include_images':True,'max_images':3},.04)
    assert len(snapshot['_image_items'])==3
    assert all(i['size']==[16,12] for i in snapshot['scene_frames']['images'])
    client.request=AsyncMock(side_effect=AssertionError('memory query must not call perception'))
    missing=await client.query({'operation':'snapshot','include_images':True,'max_images':3},.08)
    assert not missing['_image_items'] and missing['scene_frames']['status']=='missing'
    assert missing['scene_frames']['missing_images']
    frames=await client.query({'operation':'frames','times_s':[.04],'k':1,'cameras':['cam_head'],'limit':1},.04)
    assert frames['images'][0]['size']==[64,48]
