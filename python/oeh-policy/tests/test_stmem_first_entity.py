from perception_memory_helpers import observe_with_memory
from oeh_policy.memory.spatial_service import SpatialMemoryService
"""Real failure modes: static identity jitter, one-time images, async description closure."""
import copy
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_semantics import EntityDescriptions
from oeh_policy.memory.stmem_semantic_client import SemanticClient  # moved out of stmem_perception (F7b)
from oeh_policy.teacher import image_items


def observation(t=0., x=0., pixel_x=40):
    return {'label':'block','time':t,'frame_id':'world','camera':'cam_head','image_size':[640,480],
        'bbox_2d':[pixel_x,50,pixel_x+30,80],'confidence':.9,'feature':[1.,0.],
        'box':{'center':[x,0.,1.],'dimensions':[.1,.06,.02],'R':np.eye(3).tolist()}}


def test_static_lookalikes_keep_ids_through_monocular_depth_jitter(tmp_path):
    m=SpatialMemory(tmp_path);ids=m.update([observation(x=0),observation(x=.2,pixel_x=140)],0)
    for i in range(1,30):
        shift=.10 if i%2 else -.10
        seen=m.update([observation(i*.16,shift),observation(i*.16,.2-shift,140)],i*.16)
        assert seen==ids
    assert len(m.entities)==2


def test_short_occlusion_uses_positive_image_continuity_but_out_of_view_needs_reid(tmp_path):
    m=SpatialMemory(tmp_path);old=m.update([observation()],0)[0]
    m.update([], .2, visibility={old:'occluded'})
    assert m.update([observation(.4)],.4)==[old]
    m.update([], .6,visibility={old:'out_of_view'})
    assert m.update([observation(.8)],.8)[0]!=old


def test_2d_matching_does_not_mix_camera_lattices_or_collapse_two_instances(tmp_path):
    m=SpatialMemory(tmp_path);old=m.update([observation()],0)[0]
    o=observation(.1);o['camera']='cam_left_wrist'
    assert m.image_continuity(o,m.entities[old]) is None
    ids=m.update([observation(.2),observation(.2,.1)],.2)
    assert len(set(ids))==2


def description_setup(tmp_path, *, fail=False):
    m=SpatialMemory(tmp_path/'memory');o=observation();o.update(sample_index=0)
    crop=tmp_path/'crop.png';Image.new('RGB',(200,80),'red').save(crop);o['bbox_crop_path']=str(crop)
    eid=m.update([o],0)[0];o['observation_id']=m.entities[eid]['state']['evidence']
    release=threading.Event();entered=threading.Event();calls=[]
    class Client:
        cfg={'model':'fixture-gpt'}
        last_status={'call_id':'first-description'}
        def ask(self,text,paths,deadline,**kwargs):
            calls.append({'text':text,'paths':paths,**kwargs});entered.set();assert release.wait(2)
            if fail:raise TimeoutError('fixture')
            return {'objects':[{'entity_id':eid,'label_valid':False,'label':'red block',
                'description':'Small red rectangular block.','instruction_label':None}]}
    d=EntityDescriptions(m,{},tmp_path/'describer',lambda:Client())
    d.register(eid,o);d.pump();assert entered.wait(1)
    return m,o,eid,d,release,calls


def complete(d,release,now=1.):
    release.set()
    for _ in range(1000):
        if not d.results.empty():break
        time.sleep(.001)
    assert not d.results.empty();d.poll(now)


def test_first_entity_description_is_async_once_and_persists_label_validation(tmp_path):
    m,o,eid,d,release,calls=description_setup(tmp_path)
    assert m.query('current',eid)['description_status']=='inflight'
    newer={**o,'time':.1};assert m.update([newer],.1)==[eid]
    d.register(eid,newer);d.pump();assert len(calls)==1
    complete(d,release)
    state=m.query('current',eid)
    assert state['description']=='Small red rectangular block.'
    assert state['label']=='red block' and state['detector_label']=='block'
    assert state['description_status']=='ready' and state['label_validation']['valid'] is False
    assert state['description_source']['observation_id']==o['observation_id']
    assert state['description_source']['bbox_crop_sha256']==hashlib.sha256(Path(o['bbox_crop_path']).read_bytes()).hexdigest()
    assert calls[0]['downsample_k']==1 and calls[0]['image_max_edge']==32
    assert json.loads((tmp_path/'memory/entities'/eid/'entity.json').read_text())['desc']==state['description']
    d.register(eid,newer);d.pump();assert len(calls)==1
    assert not m.apply_description(eid,{'description':'replace'}, {},2.)
    d.close(2.)


def test_failed_first_attempt_is_explicit_and_never_resends_automatically(tmp_path):
    m,o,eid,d,release,calls=description_setup(tmp_path,fail=True);complete(d,release)
    assert m.query('current',eid)['description_status']=='failed'
    d.register(eid,o);d.pump();assert len(calls)==1
    d.close(1.)


def test_semantic_bbox_uses_32_edge_without_global_k4(tmp_path):
    s=SemanticClient.__new__(SemanticClient);s.directory=tmp_path;s.statuses=[];s.prompt='perception'
    s.cfg={'api':'openai_responses','model':'fixture','reasoning_effort':'low','request_timeout_s':10.,'image_max_edge':480,'image_downsample_k':4}
    class Client:
        def create(self,body):
            return {'output':[{'type':'function_call','call_id':'fixture','arguments':json.dumps({'result_json':'{"objects":[]}'})}]},[]
    s.client=Client();p=tmp_path/'bbox.png';Image.new('RGB',(80,40)).save(p)
    s.ask('entity bbox',[p],time.monotonic()+30,downsample_k=1,image_max_edge=32,interaction={'purpose':'first_entity_description','request_id':'fixture'})
    row=json.loads((tmp_path/'calls.jsonl').read_text().splitlines()[-1])
    assert row['image_sizes'][0]['sent']==[32,16] and row['image_sizes'][0]['k']==1
    assert Image.open(p).size==(80,40)


def test_all_three_review_views_are_k4_and_keep_raw_input(tmp_path):
    arrays={k:np.zeros((480,640,3),np.uint8) for k in ['cam_head','cam_left_wrist','cam_right_wrist']}
    _,meta=image_items(arrays,480,tmp_path,'views',downsample_k=4)
    assert len(meta)==3 and all(x['size']==[160,120] for x in meta)
    assert all(v.shape==(480,640,3) for v in arrays.values())


def test_mask_spanning_two_cards_is_saved_unassigned_without_polluting_ids(tmp_path):
    m=SpatialMemory(tmp_path)
    old=m.update([observation(pixel_x=40),observation(x=.2,pixel_x=100)],0.)
    merged=observation(.1);merged['bbox_2d']=[40,50,130,80]
    assert m.update([merged],.1)==[None] and set(m.entities)==set(old)
    next_ids=m.update([observation(.2),observation(.2,.2,100)],.2)
    assert next_ids==old
    rows=[json.loads(x) for x in (tmp_path/'history.jsonl').read_text().splitlines()]
    assert any(x['kind']=='unassigned_observation' and x['payload']['reason']=='mask_spans_known_instances' for x in rows)


def test_same_crop_hash_reuses_description_without_merging_entity_ids(tmp_path):
    m,o,eid,d,release,calls=description_setup(tmp_path)
    other={**o,'time':.1,'bbox_2d':[150,50,180,80],'box':{**o['box'],'center':[.3,0.,1.]}}
    ids=m.update([{**o,'time':.1},other],.1);second=next(x for x in ids if x!=eid)
    other['observation_id']=m.entities[second]['state']['evidence'];d.register(second,other)
    assert m.entities[second]['description_status']=='waiting_same_image'
    complete(d,release)
    assert len(calls)==1 and len(calls[0]['paths'])==1 and len(m.entities)==2
    current=m.query('current',second)
    assert current['description']=='Small red rectangular block.'
    assert current['description_source']['kind']=='cached_identical_bbox'
    assert current['description_source']['cached_from_entity']==eid
    d.close(1.)


def test_foundation_worker_never_starts_description_on_observed_or_cached_frame(tmp_path):
    from oeh_policy.stmem_perception import PerceptionWorker
    entered,release=threading.Event(),threading.Event();calls=[]
    class Models:
        calls=0
        def infer(self,rgb,k,labels):
            self.calls+=1;mask=np.zeros(rgb.shape[:2],bool);mask[2:8,2:8]=True
            return rgb,np.ones(rgb.shape[:2]),k,[{'label':'block','mask':mask,'confidence':.9}]
    class Discover:
        cfg={'model':'fixture'};statuses=[]
        def ask(self,*args,**kwargs):return {'labels':[]}
    class Describe:
        cfg={'model':'fixture'};last_status={'call_id':'async-first'}
        def ask(self,text,paths,deadline,**kw):
            calls.append((paths,kw));entered.set();assert release.wait(2)
            objects=json.loads(text.split('Indexed objects: ',1)[1])
            return {'objects':[{'entity_id':o['entity_id'],'label_valid':True,'label':'block',
                'description':'A small rectangular block.','instruction_label':None} for o in objects]}
    inp=tmp_path/'input.npz';np.savez(inp,rgb=np.full((10,10,3),100,np.uint8),
        K=[[100,0,5],[0,100,5],[0,0,1]],world_from_camera=np.eye(4))
    models=Models();w=PerceptionWorker({'identity_mode':'legacy','labels':['block'],'perception_every':3},tmp_path/'worker',models,Discover(),entity_client_factory=Describe)
    service = SpatialMemoryService(tmp_path / "worker" / "memory", {"observation_confidence_threshold": .6})
    request={'input':str(inp),'time':0.,'camera':'cam_head','frame_id':'world'}
    first=observe_with_memory(w, service, request)
    assert first['context']['entities'][0]['description_status']=='unannotated'
    assert not entered.is_set() and calls==[]
    cached=observe_with_memory(w, service, {**request,'time':.1})
    assert cached['status']=='cached' and models.calls==1
    assert cached['context']['entities'][0]['description']==''
    observe_with_memory(w, service, {**request,'time':.2});observe_with_memory(w, service, {**request,'time':.3})
    assert calls==[] and models.calls==2 and len(service.memory.entities)==1
    w.close()


@pytest.mark.asyncio
async def test_worker_shutdown_flushes_metadata_before_killing_process(tmp_path):
    import asyncio
    import sys
    from oeh_policy.stmem_runtime import SpatialWorkerClient
    flag=tmp_path/'flushed'
    code=('import sys,json,time; from pathlib import Path; '
          'x=json.loads(sys.stdin.readline()); '
          'assert x["operation"]=="close"; '
          'Path(sys.argv[1]).write_text("flushed"); '
          'print(json.dumps({"id":x["id"],"result":{"closed":True}}),flush=True); time.sleep(20)')
    client=SpatialWorkerClient.__new__(SpatialWorkerClient);client.failed=False;client.stderr=None;client.geometry_store=None
    client.process=await asyncio.create_subprocess_exec(sys.executable,'-c',code,str(flag),
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
    await asyncio.wait_for(client.close(),3.)
    assert flag.read_text()=='flushed' and client.process.returncode is not None


def test_teacher_qualifies_semantic_state_and_supplied_protocol_without_changing_review():
    from oeh_policy.teacher import runtime_prompt,prompt_text
    runtime=SimpleNamespace(cfg={'mode':'review','review':{}},contract=SimpleNamespace(benchmark='robodojo'))
    original=prompt_text(None,'robodojo')
    # Runtime assembles the mode-specific contract inside the base prompt; its
    # canonical insertion point is not necessarily the end of prompt_text().
    assert runtime_prompt(runtime).startswith(original.split('\n\n')[0])
    assert 'The conversation is your only memory' in runtime_prompt(runtime)
    # Review mode is the gen72 Review's prompt exactly, without the execution contract (18a4d4d73).
    assert runtime_prompt(runtime)==prompt_text(None,'robodojo',review=True)
    assert 'Active execution contract' not in runtime_prompt(runtime)
    runtime.cfg.update(mode='review-stmem',stmem={})
    revised=runtime_prompt(runtime)
    assert 'No helper LLM performs discovery' in revised and 'memory_update_response' in revised
    assert 'The conversation is your only memory' not in revised


def test_initial_vlm_description_is_a_hint_for_first_gpt_refinement(tmp_path):
    m=SpatialMemory(tmp_path/'memory');m.set_instruction('Move the red block.')
    o=observation();o.update(sample_index=0,description='A blue object.',description_source={'kind':'upstream_vlm'})
    crop=tmp_path/'crop.png';Image.new('RGB',(80,40),'red').save(crop);o['bbox_crop_path']=str(crop)
    eid=m.update([o],0)[0];o['observation_id']=m.entities[eid]['state']['evidence']
    release=threading.Event();entered=threading.Event();texts=[]
    class Client:
        cfg={'model':'fixture'};last_status={}
        def ask(self,text,paths,deadline,**kwargs):
            texts.append(text);entered.set();assert release.wait(2)
            return {'objects':[{'entity_id':eid,'label_valid':True,'label':'block',
                'description':'Small red rectangular block.','instruction_label':None,
                    'description_corrections':[{'attribute':'color','old_text':'blue','new_text':'red',
                        'instruction_phrase':'red block','supported_by_rgb':True}]}]}
    d=EntityDescriptions(m,{},tmp_path/'describer',Client);d.register(eid,o);d.pump()
    assert entered.wait(1)
    assert 'Move the red block.' in texts[0] and 'A blue object.' in texts[0] and 'upstream_vlm' in texts[0]
    complete(d,release);assert m.query('current',eid)['description']=='A red object.'
    m.update([{**o,'time':.1,'description':'Stale upstream description.'}],.1)
    assert m.query('current',eid)['description']=='A red object.'
    d.close(1.)


def test_first_entity_mode_never_calls_reid_even_when_tracker_requests_it(tmp_path):
    from oeh_policy.stmem_perception import PerceptionWorker
    class Models:
        def infer(self,rgb,k,labels):return rgb,np.ones(rgb.shape[:2]),k,[]
    class Semantic:
        cfg={'model':'fixture'};statuses=[]
        def ask(self,text,paths,deadline,**kwargs):
            assert not text.startswith('Image 0'), 'Repeated ReID must stay disabled'
            return {'labels':[]}
    source=tmp_path/'source.npz'
    np.savez(source,rgb=np.full((10,10,3),100,np.uint8),K=[[100,0,5],[0,100,5],[0,0,1]],world_from_camera=np.eye(4))
    worker=PerceptionWorker({'identity_mode':'legacy','description_mode':'first_entity_once','labels':['card']},tmp_path/'worker',models=Models(),semantic=Semantic())
    service = SpatialMemoryService(tmp_path / "worker" / "memory", {"observation_confidence_threshold": .6})
    requested=[]
    def tracker(observations,now,**kwargs):
        requested.append(now)
        assert kwargs['reidentify']({'observation':{},'candidates':[{'entity_id':'old'}]}) is None
        return []
    service.memory.update=tracker
    for i in range(2):observe_with_memory(worker, service, {'input':str(source),'time':i*.1,'camera':'head','frame_id':'world'})
    assert len(requested)==2
    worker.close()
