"""Task-independent mask audit and exact pixel-space publication contracts."""
import copy
import json
import numpy as np
import pytest

from oeh_policy.perception.pixel_coordinates import original_bbox
from oeh_policy.perception.segmentation_audit import retain_masks
from oeh_policy.context.stmem_events import SpatialEvents
from oeh_policy.memory.stmem import SpatialMemory
from test_stmem_first_entity import observation


def test_crop_anisotropic_map_roundtrip_and_public_ray():
    a = np.array([[.5, 0, -30], [0, .25, -10], [0, 0, 1.]])
    b = [10, 5, 30, 25]
    mapped = original_bbox(b, a, [480, 640])
    assert mapped['bbox_2d'] == [80, 60, 120, 140]
    k = np.array([[400.,0,320], [0,400,240], [0,0,1]])
    original = np.array([100, 100, 1.])
    assert np.allclose(np.linalg.inv(a @ k) @ (a @ original), np.linalg.inv(k) @ original)
    assert mapped['image_size'] == [640,480]


@pytest.mark.parametrize('a', [np.zeros((3,3)), [[1,0,0],[0,1,0],[1,0,1]], [[float('nan'),0,0],[0,1,0],[0,0,1]]])
def test_invalid_supplied_affine_never_falls_back_to_size_ratios(a):
    with pytest.raises(ValueError):original_bbox([1,2,3,4], a, [480,640])


def test_legacy_without_affine_and_outside_bounds():
    assert original_bbox([1,2,3,4], None, [480,640])['status'] == 'unknown'
    with pytest.raises(ValueError):original_bbox([0,0,650,480], np.eye(3), [480,640])


def test_filter_audit_preserves_competing_labels_without_duplicate_instances():
    m=np.ones((6,6));small=np.zeros((6,6));small[:2,:2]=1
    detections,audit=retain_masks([('cup',[m],[.8]),('vase',[m,small,np.ones((2,3))],[.9,.7,.8]),
                                  ('sphere',[],[])],(6,6),confidence_threshold=.5)
    assert len(detections)==1 and detections[0]['label']=='cup'
    assert [x['label'] for x in detections[0]['label_candidates']]==['cup','vase']
    row=audit['labels'][1]
    assert row=={'label':'vase','processor_returned':3,'shape_rejected':1,'area_rejected':1,'duplicate_merged':1,'retained':0}
    assert audit['labels'][2]['processor_returned']==0
    assert audit['confidence_rejected'] is None  # processor does not expose raw candidates
    json.dumps(audit,allow_nan=False)


def test_filter_audit_rejects_misaligned_scores():
    with pytest.raises(ValueError):retain_masks([('x',[np.ones((6,6))],[])],(6,6),confidence_threshold=.5)


def test_current_anchor_complete_and_dormant_preserve_dated_original_pixels(tmp_path):
    m=SpatialMemory(tmp_path, require_confirmation=True, foundation_only=True)
    first=observation();first['completeness']='complete'
    first['pixel_geometry']={**original_bbox(first['bbox_2d'],np.eye(3),[200,200]),
                             'observed_at':0.,'camera':'cam_head','scene_frame_id':'scene0'}
    eid=m.update([first],0)[0]
    assert m.query('initial',eid)['initial_anchor']['pixel_geometry']==first['pixel_geometry']
    assert m.query('current',eid,now=0)['last_complete']['pixel_geometry']==first['pixel_geometry']
    later=copy.deepcopy(first);later.update(time=.1,observation_id='later')
    later['pixel_geometry']['observed_at']=.1
    m.update([later],.1)
    assert m.query('current',eid,now=.1)['pixel_geometry']['observed_at']==.1
    m.update([],.2,visibility={eid:'out_of_view'})
    stale=m.query('current',eid,now=.2)['pixel_geometry']
    assert stale['observed_at']==.1  # no claim that a historical bbox is current


def test_pixel_clock_changes_do_not_repeat_context_but_bbox_changes_do():
    e={'entity_id':'e','pixel_geometry':{'status':'mapped','bbox_2d':[1,2,3,4],
       'observed_at':0,'scene_frame_id':'a'}}
    stream=SpatialEvents();assert stream.notify({'entities':[e]})
    e['pixel_geometry'].update(observed_at=1,scene_frame_id='b')
    assert stream.notify({'entities':[e]}) is None
    e['pixel_geometry']['bbox_2d']=[2,2,4,4]
    assert stream.notify({'entities':[e]})['entities'][0]['pixel_geometry']['observed_at']==1


def test_confidence_observer_reads_same_forward_once_and_restores_binding(monkeypatch):
    from oeh_policy.perception import segmentation_audit as audit
    class Model:
        def forward_grounding(self):
            self.calls += 1
            return {'probabilities': [.1,.5,.9]}
    model=Model();model.calls=0
    monkeypatch.setattr(audit,'grounding_probabilities',lambda result:result['probabilities'])
    with audit.observe_confidence_filter(model,.5) as trace:
        result=model.forward_grounding()
    assert result['probabilities']==[.1,.5,.9] and model.calls==1
    assert trace['confidence_rejected']==2 and trace['confidence_retained']==1
    assert 'forward_grounding' not in vars(model)
    # A diagnostic adapter mismatch cannot discard successful model output.
    monkeypatch.setattr(audit,'grounding_probabilities',lambda result:1/0)
    with audit.observe_confidence_filter(model,.5) as trace:
        assert model.forward_grounding()==result
    assert trace['status']=='unavailable' and model.calls==2
    with pytest.raises(RuntimeError):
        with audit.observe_confidence_filter(model,.5):
            raise RuntimeError('model failure')
    assert 'forward_grounding' not in vars(model)


def test_detector_alternatives_are_visible_evidence_not_automatic_aliases(tmp_path):
    m=SpatialMemory(tmp_path, require_confirmation=True, foundation_only=True)
    obs=observation();obs['detector_label_candidates']=[{'label':'fixture','confidence':.8},{'label':'other','confidence':.9}]
    eid=m.update([obs],0)[0]
    current=m.query('current',eid,now=0)
    assert current['detector_label_candidates']==obs['detector_label_candidates']
    assert 'other' not in current['aliases']
    assert len(m.entities)==1
