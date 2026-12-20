import copy
import time
import json
from PIL import Image
from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_completeness import record,apply,COMPLETENESS_PROMPT
from test_stmem_confirmation import obs
from test_stmem_events import confirmed


def test_completeness_uses_vlm_evidence_not_old_area(tmp_path):
    m,eid=confirmed(tmp_path)
    rotated=obs(tmp_path,.2);rotated['bbox_2d']=[20,20,50,100]
    assert not m.identity.full_for(rotated,eid)
    record(m,rotated,{'completeness':'complete','description':'Whole rotated card silhouette.'},{'call_id':'fixture'},.3)
    assert m.identity.full_for(rotated,eid)
    assert rotated['completeness_evidence']['observed_at']==.2
    assert rotated['completeness_evidence']['known_at']==.3
    changed={**rotated,'completeness':'unknown','bbox_2d':[20,20,50,50]}
    assert not m.identity.full_for(changed,eid)


def test_invalid_or_truncated_judgment_never_establishes_full_geometry(tmp_path):
    m=SpatialMemory(tmp_path/'m');o=obs(tmp_path)
    for item in [{'completeness':'complete'},{'completeness':'mostly','description':'Card'}]:
        assert record(m,o,item,{},0)['completeness']=='unknown'
    o['boundary_truncated']=True
    assert record(m,o,{'completeness':'complete','description':'Card'},{},0)['completeness']=='occluded'
    apply(m,o);assert o['completeness']=='occluded'
