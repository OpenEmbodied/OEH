import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
from PIL import Image
import pytest
from oeh_policy.stmem import SpatialMemory
from oeh_policy.memory.stmem_semantic_client import SemanticClient  # moved out of stmem_perception (F7b)
from oeh_policy.teacher import TeacherUnavailable


def test_object_frames_are_portable_ordered_and_record_invisibility(tmp_path):
    p=tmp_path/'crop.png';Image.new('RGB',(4,4),'red').save(p)
    mask=tmp_path/'mask.png';Image.new('L',(4,4),255).save(mask)
    mem=SpatialMemory(tmp_path/'memory')
    obs={'label':'block','description':'red block','time':0.,'frame_id':'world','confidence':.9,
         'completeness':'complete','feature':[1.,0.], 'bbox_2d':[0,0,4,4],
         'crop_path':str(p),'mask_path':str(mask),
         'box':{'center':[0.,0.,1.],'dimensions':[.1,.1,.1],'R':np.eye(3).tolist()}}
    eid=mem.update([obs],0.)[0];obs['time']=1.;obs['box']['center'][0]=.01
    assert mem.update([obs],1.)==[eid]
    mem.update([],2.,visibility={eid:'out_of_view'})
    d=tmp_path/'memory/entities'/eid
    rows=[json.loads(l) for l in (d/'trajectory.jsonl').read_text().splitlines()]
    assert [r['sample_index'] for r in rows]==[0,1,2]
    assert rows[2]['observed'] is False and rows[2]['state']['visibility']=='out_of_view'
    assert rows[1]['t'][0]==.01 and rows[0]['desc']=='red block'
    for key in ['bbox','R','t','dim','label','desc']:assert key in rows[0]
    assert (d/rows[0]['assets']['crop_path']).is_file()
    assert (d/'frames/000001/mask.png').is_file()
    assert json.loads((d/'entity.json').read_text())['current']['visibility']=='out_of_view'


def fake_semantic(tmp_path, fail=False):
    s=SemanticClient.__new__(SemanticClient);s.directory=tmp_path;s.statuses=[];s.prompt='perception'
    s.cfg={'api':'openai_responses','model':'fixture','reasoning_effort':'low','request_timeout_s':10.,'image_max_edge':48}
    class Client:
        def create(self,body):
            assert body['input']
            if fail:raise TeacherUnavailable('fixture provider failure',[{'type':'TimeoutError','seconds':10,'code':'interrupted'}])
            return {'output':[{'type':'function_call','call_id':'fixture','arguments':json.dumps({'result_json':'{"objects":[]}'})}]},[]
    s.client=Client();return s


def test_semantic_timeout_does_not_shrink_future_budget_and_keeps_root_diagnostics(tmp_path):
    p=tmp_path/'image.png';Image.new('RGB',(100,80)).save(p)
    s=fake_semantic(tmp_path,True)
    with pytest.raises(TeacherUnavailable):s.ask('discover',[p],time.monotonic()+5,interaction={'purpose':'initial_scene_discovery','request_id':'fixture1'})
    assert s.cfg['request_timeout_s']==10.
    row=json.loads((tmp_path/'calls.jsonl').read_text().splitlines()[-1])
    assert row['reason']=='request_timeout' and row['errors'][0]['code']=='interrupted'
    s.client=fake_semantic(tmp_path).client
    assert s.ask('discover',[p],time.monotonic()+20,interaction={'purpose':'initial_scene_discovery','request_id':'fixture2'})=={'objects':[]}
    assert s.cfg['request_timeout_s']==10.
