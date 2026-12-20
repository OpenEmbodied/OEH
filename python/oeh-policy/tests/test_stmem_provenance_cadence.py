from perception_memory_helpers import observe_with_memory
from oeh_policy.memory.spatial_service import SpatialMemoryService
import json
from pathlib import Path
import numpy as np
from PIL import Image
from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_perception import PerceptionWorker


def obs(label='block',desc='a red cube',x=0.,time=0):
    return {'label':label,'description':desc,'time':time,'frame_id':'world','confidence':.9,
            'completeness':'complete','feature':[1.,0.],
            'box':{'center':[x,0.,1.],'dimensions':[.1,.1,.1],'R':np.eye(3).tolist()}}


def test_decisive_instruction_binding_changes_context_label_without_detector_change(tmp_path):
    m=SpatialMemory(tmp_path);m.set_instruction('Pick up the Red Cube and put it away.')
    eid=m.update([obs()],0)[0]
    r=m.resolve('red cube');assert r['status']=='resolved' and r['context_label_changed']
    current=m.query('current',eid)
    assert current['label']=='Red Cube' and current['detector_label']=='block'
    assert m.resolve('Red Cube')['best']['entity_id']==eid
    assert m.update([obs(time=1)],1)==[eid]
    m.set_instruction('Put away the object.')
    assert m.query('current',eid)['label']=='block'


def test_ambiguous_and_non_instruction_queries_do_not_relabel(tmp_path):
    m=SpatialMemory(tmp_path);m.set_instruction('Pick up the red cube.')
    ids=m.update([obs(x=0),obs(x=.2)],0)
    assert m.resolve('red cube')['status']=='ambiguous'
    assert all(m.query('current',eid)['label']=='block' for eid in ids)
    m2=SpatialMemory(tmp_path/'second');m2.update([obs()],0)
    assert not m2.resolve('red cube')['context_label_changed']


def test_bbox_description_provenance_geometry_and_every_three_samples(tmp_path):
    class Models:
        calls=0
        def infer(self,rgb,k,labels):
            self.calls+=1
            mask=np.zeros(rgb.shape[:2],bool);mask[2:8,2:8]=True;mask[4,4]=False
            return rgb,np.ones(rgb.shape[:2]),k,[{'label':'block','mask':mask,'confidence':.9}]
    class Semantic:
        cfg={'model':'fixture-vlm'}
        statuses=[]
        last_status={'call_id':'describe-1'}
        def ask(self,text,paths,deadline):
            if text.startswith('Describe'):
                self.seen=paths
                assert np.asarray(Image.open(paths[0]))[2,2].tolist()==[100,100,100]
                return {'objects':[{'index':0,'description':'red cube','completeness':'complete','frontality':1.,'instruction_label':'red cube'}]}
            return {'labels':[]}
    inp=tmp_path/'input.npz';k=np.array([[100.,0,5],[0,100.,5],[0,0,1]])
    t=np.eye(4);t[0,3]=.2
    np.savez(inp,rgb=np.full((10,10,3),100,np.uint8),K=k,world_from_camera=t)
    models=Models();sem=Semantic()
    w=PerceptionWorker({'identity_mode':'legacy','labels':['block'],'perception_every':3,'describe_every':1,'description_mode':'legacy_periodic'},tmp_path/'worker',models=models,semantic=sem)
    service = SpatialMemoryService(tmp_path / "worker" / "memory", {"observation_confidence_threshold": .6})
    results=[observe_with_memory(w, service, {'input':str(inp),'time':i*.1,'camera':'head','frame_id':'world','instruction':'Pick the red cube.'}) for i in range(4)]
    assert models.calls==2 and [r['status'] for r in results]==['ok','cached','cached','ok']
    assert results[1]['context']['entities'][0]['age_s']==.1
    assert results[1]['context']['entities'][0]['visibility']=='unknown'
    entity=results[-1]['context']['entities'][0]
    assert entity['label']=='block' and entity['description']==''
    assert entity['description_source'] is None
    raw=service.memory.entities[entity['entity_id']]['state']
    assert np.isclose(raw['box']['center'][0],.195) and np.isclose(raw['box']['center'][2],1.)
    assert np.allclose(entity['box']['center'], raw['box']['center'])
    assert entity['geometry_scope'] == 'observed_visible_surface'
    assert entity['last_complete'] is None # Surface measurement does not certify a complete pose.
    directory=tmp_path/'worker/memory/entities'/entity['entity_id']
    row=json.loads((directory/'frames/000000/metadata.json').read_text())
    assert row['observation']['geometry_provenance']['frame_id']=='world'
    assert (directory/row['assets']['bbox_crop_path']).is_file()
    skipped=json.loads((directory/'frames/000001/metadata.json').read_text())
    assert skipped['reason']=='scheduled_skip' and not skipped['observed']
    assert not skipped['assets']


def test_geometry_only_update_preserves_description_and_visibility_has_its_own_clock(tmp_path):
    m=SpatialMemory(tmp_path)
    first=obs();first['description_source']={'kind':'vlm_bbox_crop','sample_index':0}
    eid=m.update([first],0)[0]
    newer=obs(desc='',time=1);newer['confidence']=1.
    assert m.update([newer],1)==[eid]
    assert m.query('current',eid)['description']=='a red cube'
    assert m.query('current',eid)['description_source']['sample_index']==0
    m.update([],2,visibility={eid:'out_of_view'})
    assert m.query('current',eid,now=2)['visibility']=='out_of_view'
    assert m.query('current',eid,now=3)['visibility']=='unknown'
