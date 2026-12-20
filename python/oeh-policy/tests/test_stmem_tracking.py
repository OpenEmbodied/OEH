import copy
import time
import numpy as np
from scipy.ndimage import shift
from oeh_policy.stmem_tracking import propagate_mask
from test_stmem_events import confirmed
from test_stmem_confirmation import obs


def test_mask_translation_is_search_prediction_and_rejects_featureless_images():
    image=np.random.default_rng(123).integers(0,255,(100,120,3),dtype=np.uint8)
    mask=np.zeros((100,120),bool);mask[30:50,35:55]=True
    moved=shift(image,(7,12,0),order=0,mode='constant')
    prediction=propagate_mask(image,moved,mask)
    assert prediction['translation_pixels']==[12,7]
    assert prediction['bbox_2d']==[47,37,67,57] and prediction['status']=='predicted'
    assert propagate_mask(np.zeros_like(image),np.zeros_like(image),mask) is None


def test_merge_confirms_only_connected_suffix_and_keeps_old_conflict(tmp_path):
    m,eid=confirmed(tmp_path)
    for t,x in [(.2,20),(.3,200),(.4,25)]:
        o=obs(tmp_path,t,completeness='partial');o['bbox_2d']=[x,20,x+30,50];o['observation_id']=str(t)
        m.sample_index+=1
        m.identity.attach_tentative(o,set(),t,forced_owner=eid)
    complete=obs(tmp_path,.5,completeness='complete')
    m.update([complete],.5)
    rows=m.identity.tentative[eid]
    assert [r['status'] for r in rows]==['active','active','deleted']
    assert m.query('current',eid)['visibility']=='visible'
    assert len(m.entities[eid]['tracking_observations'])==1


def test_dormant_identity_stays_unresolved_without_primary_llm_evidence(tmp_path):
    m,eid=confirmed(tmp_path)
    m.update([],3.,visibility={eid:'out_of_view'})
    current=obs(tmp_path,3.1,x=200,completeness='complete')
    assert m.update([current],3.1,reidentify=lambda evidence:None)==[None]
    assert len(m.entities)==1
