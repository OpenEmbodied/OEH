from perception_memory_helpers import observe_with_memory
from oeh_policy.memory.spatial_service import SpatialMemoryService
import copy
import json
import threading
import time
import numpy as np
from PIL import Image
from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_confirmation import ObservationReviews


def obs(tmp_path,t=0.,x=20,label='card',completeness='unknown'):
    path=tmp_path/f'{x}.png';Image.new('RGB',(60,30),'white').save(path)
    return {'label':label,'time':t,'frame_id':'world','camera':'head','image_size':[640,480],
        'bbox_2d':[x,20,x+60,50],'confidence':.95,'feature':[1.,0.], 'sample_index':int(t*10),
        'box':{'center':[x/1000,0,1.],'R':np.eye(3).tolist(),'dimensions':[.1,.05,.01]},
        'bbox_crop_path':str(path),'crop_path':str(path),'completeness':completeness}


def response(cid,**overrides):
    item={'candidate_id':cid,'accepted':True,'completeness':'complete','label_valid':True,'label':'card',
        'description':'White rectangular number card.','instruction_label':None,
        'instruction_mentioned':True,'interactable':False,'avoid_interaction':True}
    return {**item,**overrides}


def test_tentative_and_complete_unconfirmed_never_create_entity(tmp_path):
    m=SpatialMemory(tmp_path/'m',require_confirmation=True)
    for i in range(3):assert m.update([obs(tmp_path,i*.1,completeness='complete')],i*.1)==[None]
    assert not m.entities and not (tmp_path/'m/entities').exists()
    cid=next(iter(m.identity.pending));assert m.identity.pending[cid]['observations']==3
    assert m.identity.confirm(cid,response(cid),{'kind':'fixture'},.3)
    eid=m.update([obs(tmp_path,.4)],.4)[0]
    assert eid and len(m.entities)==1 and m.query('current',eid)['identity_status']=='confirmed'
    assert m.query('current',eid)['avoid_interaction'] is True
    m.update([],3.,visibility={eid:'occluded'});assert m.entities[eid]['lifecycle']=='dormant'
    assert m.update([obs(tmp_path,3.1)],3.1)==[eid] # positive bbox + appearance return
    assert m.entities[eid]['lifecycle']=='active'


def test_legacy_gpt_geometry_scores_cannot_veto_measured_complete_object(tmp_path):
    for i,score in enumerate([None, {'R':None,'t':.53,'dim':.53}, {'R':.1,'t':.9,'dim':.9}]):
        m=SpatialMemory(tmp_path/str(i),require_confirmation=True);original=obs(tmp_path)
        m.update([original],0.);cid=next(iter(m.identity.pending))
        assert m.identity.confirm(cid,response(cid,geometry_confidence=score),{},.1)
        eid=m.update([obs(tmp_path,.2)],.2)[0]
        assert eid and len(m.entities)==1
        assert 'geometry_review' not in m.entities[eid]
        assert 'geometry_confidence' not in m.entities[eid]['confirmation']['item']
        assert m.entities[eid]['state']['box']==original['box']


def test_similar_bbox_label_conflict_does_not_create_duplicate(tmp_path):
    m=SpatialMemory(tmp_path/'m',require_confirmation=True)
    m.update([obs(tmp_path,x=200)],0.);cid=next(iter(m.identity.pending))
    m.identity.confirm(cid,response(cid),{},.1);eid=m.update([obs(tmp_path,.2,x=200)],.2)[0]
    assert eid
    assert m.update([obs(tmp_path,.3,x=200,label='button')],.3)==[None]
    assert len(m.entities)==1
    assert not any(p['latest']['label']=='button' for p in m.identity.pending.values())
    assert 'invalid_tentative' in (tmp_path/'m/history.jsonl').read_text()


def test_initial_scene_once_then_new_object_bbox_only_and_responses_saved(tmp_path):
    m=SpatialMemory(tmp_path/'m',require_confirmation=True);m.set_instruction('Read the cards.')
    scene=tmp_path/'scene.png';Image.new('RGB',(640,480),'gray').save(scene)
    calls=[]
    class Client:
        def ask(self,prompt,paths,deadline,**kw):
            items=json.loads(prompt.split(' Candidates: ',1)[1]);calls.append((prompt,paths,kw))
            return {'objects':[response(i['candidate_id']) for i in items],
                    'uncovered_objects':[{'label':'tray','bbox_normalized':[0,.5,1,1]}]}
    labels=['card'];review=ObservationReviews(m,{},tmp_path/'review',Client,labels)
    def finish():
        for _ in range(1000):
            if not review.results.empty():break
            time.sleep(.001)
        assert not review.results.empty();review.poll(.1)
    m.update([obs(tmp_path)],0.);review.pump(scene,0.);finish()
    assert 'geometry_confidence' not in calls[0][0] and 'Low confidence suppresses' not in calls[0][0]
    assert '"geometry"' not in calls[0][0]
    assert len(calls[0][1])==2 and Image.open(calls[0][1][0]).size==(160,120)
    assert Image.open(calls[0][1][1]).size==(32,16) and 'tray' in labels
    assert m.update([obs(tmp_path,.2)],.2)[0]
    m.update([obs(tmp_path,.3),obs(tmp_path,.3,x=200)],.3);review.pump(scene,.3);finish()
    assert len(calls)==2 and len(calls[1][1])==1 and 'no repeated whole-scene audit' in calls[1][0]
    assert len(list((tmp_path/'review').glob('response-*.json')))==2
    review.close(.4)


def test_foundation_worker_admits_unannotated_entity_without_llm_confirmation(tmp_path):
    from oeh_policy.stmem_perception import PerceptionWorker
    class Models:
        def infer(self,rgb,k,labels):
            mask=np.zeros(rgb.shape[:2],bool);mask[2:8,2:8]=True
            return rgb,np.ones(rgb.shape[:2]),k,[{'label':'card','mask':mask,'confidence':.9}]
    class Semantic:
        cfg={'model':'fixture'};statuses=[]
    class Review:
        def ask(self,prompt,paths,deadline,**kwargs):
            items=json.loads(prompt.split(' Candidates: ',1)[1])
            return {'objects':[response(i['candidate_id']) for i in items]}
    source=tmp_path/'input.npz';np.savez(source,rgb=np.full((10,10,3),100,np.uint8),K=[[100,0,5],[0,100,5],[0,0,1]],world_from_camera=np.eye(4))
    worker=PerceptionWorker({'labels':['card'],'perception_every':3},tmp_path/'worker',Models(),Semantic(),entity_client_factory=Review)
    service = SpatialMemoryService(tmp_path / "worker" / "memory", {"observation_confidence_threshold": .6})
    request={'input':str(source),'time':0.,'camera':'head','frame_id':'world','instruction':'Read the cards.'}
    first=observe_with_memory(worker, service, request)
    entities=first['context']['entities']
    assert len(entities)==1 and entities[0]['identity_status']=='foundation_track'
    assert entities[0]['description']=='' and entities[0]['semantic_annotation'] is None
    assert first['semantic_calls']==[]
    assert worker.confirmations is None and worker.descriptions is None and worker.semantic is None
    assert first['context']['initial_review_status']=='not_required_foundation_models'
    cached=observe_with_memory(worker, service, {**request,'time':.1})
    assert cached['status']=='cached' and len(cached['context']['entities'])==1
    worker.close()


def test_incomplete_observation_can_be_reviewed_again_only_after_fuller_evidence(tmp_path):
    m=SpatialMemory(tmp_path/'m',require_confirmation=True)
    small=obs(tmp_path);small['bbox_2d']=[20,20,60,50]
    m.update([small],0.);cid=next(iter(m.identity.pending))
    m.identity.pending[cid]['review_attempted']=True
    m.identity.confirm(cid,response(cid,accepted=False,completeness='partial'),{},.1)
    assert m.update([{**small,'time':.2}],.2)==[None]
    assert m.identity.pending[cid]['review_attempted'] is True
    assert m.update([obs(tmp_path,.3)],.3)==[None]
    assert m.identity.pending[cid]['status']=='proposed' and m.identity.pending[cid]['review_attempted'] is False
    assert not m.entities


async def initial_runtime(status):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock,Mock
    from oeh_policy.runtime import Runtime
    runtime=Runtime.__new__(Runtime);runtime.replay=None
    runtime.cfg={'stmem':{'identity_mode':'confirmed','perception_policy':'foundation-models','description_timeout_s':90},'review':{'call_seconds':90,'hold_reserve_s':12}}
    runtime.review=SimpleNamespace(packet={'request_id':'r','spatial_context':{'initial_review_status':status}},finished={})
    runtime.gate=SimpleNamespace(stop=Mock())
    runtime._review_harness=AsyncMock(return_value=['hold_row'])
    return runtime


import pytest
@pytest.mark.asyncio
async def test_retired_initial_audit_cannot_hold_foundation_policy():
    from oeh_policy.runtime import Runtime
    from unittest.mock import Mock
    runtime=await initial_runtime('pending')
    runtime.review.failed={'r':'fixture failure'}
    runtime._review_fatal_check=Mock()
    assert await Runtime._review_get_action(runtime)==['hold_row']
    assert runtime._review_harness.call_args.args[0]=='fallback'
    assert runtime.review.finished=={}
    runtime.gate.stop.assert_not_called()
