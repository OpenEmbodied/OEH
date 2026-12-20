"""Model-directed spatial reads must be bounded, time-correct and image opt-in."""
import base64
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
import numpy as np
from PIL import Image
import pytest
from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_queries import query_memory
from oeh_policy.teacher import TeacherBrain


def memory_with_images(tmp_path):
    memory=SpatialMemory(tmp_path/'memory')
    ids=[]
    for i,color in enumerate(['red','blue']):
        crop=tmp_path/f'{i}.png';Image.new('RGB',(120,60),color).save(crop)
        obs={'label':'card','time':float(i),'frame_id':'world','camera':'head','image_size':[640,480],
             'bbox_2d':[20,20,140,80],'confidence':.9,'feature':[1.,0.],
             'box':{'center':[0,0,1],'dimensions':[.1,.06,.02],'R':np.eye(3).tolist()},
             'bbox_crop_path':str(crop),'crop_path':str(crop),'sample_index':i}
        ids.append(memory.update([obs],float(i),sample_index=i)[0])
    assert ids[0]==ids[1]
    return memory,ids[0]


def test_query_requires_opt_in_and_never_returns_future_images(tmp_path):
    m,eid=memory_with_images(tmp_path)
    assert '_image_items' not in query_memory(m,'current',entity_id=eid)
    result=query_memory(m,'at',entity_id=eid,start=.5,include_images=True,image_kind='both',max_images=2)
    assert len(result['_image_items'])==2 and all(i['observed_time']==0 for i in result['images'])
    image=Image.open(io.BytesIO(base64.b64decode(result['_image_items'][0]['image_url'].split(',')[1])))
    assert image.size==(32,16) and image.getpixel((0,0))==(255,0,0)
    assert (m.directory/result['images'][0]['artifact']).is_file()
    with pytest.raises(ValueError):query_memory(m,'at',entity_id=eid,start=-1,include_images=True)


def test_query_fields_pagination_and_path_confinement(tmp_path):
    m,eid=memory_with_images(tmp_path)
    a=query_memory(m,'trajectory',entity_id=eid,fields=['box'],limit=1)
    assert a['next_offset']==1 and 'box' in a['states'][0] and 'velocity_m_s' not in a['states'][0]
    b=query_memory(m,'trajectory',entity_id=eid,limit=1,offset=1)
    assert b['states'][0]['time']==1. and b['next_offset'] is None
    for kwargs in ({'limit':33},{'max_images':33},{'fields':['private_path']},{'start':float('nan')}):
        with pytest.raises(ValueError):query_memory(m,'current',entity_id=eid,**kwargs)
    archive=m.directory/'entities'/eid/'trajectory.jsonl'
    rows=[json.loads(s) for s in archive.read_text().splitlines()]
    for r in rows:r['assets']['bbox_crop_path']='../../../../0.png'
    archive.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert '_image_items' not in query_memory(m,'current',entity_id=eid,include_images=True)


@pytest.mark.asyncio
async def test_explicit_query_images_reach_next_teacher_turn_without_motion(tmp_path):
    m,eid=memory_with_images(tmp_path);closed={'value':False}
    brain=TeacherBrain.__new__(TeacherBrain)
    packet={'request_id':'r','decision':1,'sim_time_s':1.,'spatial_context':{'entities':[]}}
    query={'kind':'memory_query','operation':'current','entity_id':eid,'include_images':True}
    async def execute(*args):
        closed['value']=True
        return query_memory(m,'current',entity_id=eid,include_images=True)
    events=[];answers=[]
    brain.runtime=SimpleNamespace(output=tmp_path, review=SimpleNamespace(closed=lambda _:closed['value']),
        stmem=SimpleNamespace(query=execute),cfg={'stmem':{'max_query_calls':2}},emit=lambda *args:events.append(args))
    from oeh_policy.memory.episode_memory import EpisodeMemory
    brain.runtime.memory = EpisodeMemory(tmp_path / 'episode-memory')
    brain.runtime.stmem.read_scene_frame = AsyncMock(return_value={'status': 'not_observed', 'snapshot': None})
    brain.runtime.memory.observe(packet, {})
    brain.runtime.stmem.read_snapshot = AsyncMock(return_value={'status': 'ok', 'snapshot': {'entities': []}})
    brain.runtime.stmem.set_working_set = AsyncMock()
    brain.cfg={};brain.invalid=0;brain.views=3
    brain.conversation=SimpleNamespace(add_packet=lambda *args:answers.append(args),add_error=lambda _:None)
    brain._call=AsyncMock(return_value={'arguments':json.dumps({'action':query,'stmem_working_set':{'phase':'inspect','entity_ids':[],'reason':'Resolve objects'}})});brain._propose=AsyncMock()
    await brain._decide(None,packet,[])
    assert len(answers[-1][1])==1 and answers[-1][1][0]['type']=='input_image'
    assert json.loads(answers[-1][0])['memory_result']['images'][0]['explicit_model_request']
    assert all('_image_items' not in str(payload) for kind,payload in events if kind=='stmem_query')
    brain._propose.assert_not_called()
