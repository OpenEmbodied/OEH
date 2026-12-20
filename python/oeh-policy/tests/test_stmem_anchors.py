import copy
import numpy as np
from oeh_policy.stmem_queries import query_memory,validate_query,query_schemas
from test_stmem_events import confirmed
from test_stmem_confirmation import obs


def test_initial_anchor_remains_fixed_as_current_object_moves(tmp_path):
    m,eid=confirmed(tmp_path);anchor=copy.deepcopy(m.entities[eid]['initial_anchor'])
    moved=obs(tmp_path,.2,completeness='complete');moved['box']['center'][0]+=.05
    m.update([moved],.2)
    result=query_memory(m,'initial',entity_id=eid,include_images=True)
    assert result['initial_anchor']==anchor and anchor['observed_at']==0.
    assert anchor['known_at']==.05
    assert result['images'][0]['selection']=='initial_anchor' and len(result['_image_items'])==1
    assert m.entities[eid]['state']['box']['center']!=anchor['box']['center']
    validate_query({'kind':'memory_query','operation':'initial','entity_id':eid,'include_images':True})


def test_non_t_shape_does_not_receive_t_specific_semantic_heading(tmp_path):
    from oeh_policy.stmem_anchors import make_anchor
    observation=obs(tmp_path)
    anchor=make_anchor(observation,known_at=0.)
    direction=anchor['semantic_direction_2d']
    assert direction['status']=='unknown'
    assert direction['reason']=='semantic_direction_deferred_until_global_front_is_defined'
    assert anchor['front_reference'] is None
    assert direction['direction_stem_to_crossbar'] is None


def test_t_shape_also_has_no_runtime_heading_without_defined_front(tmp_path):
    from oeh_policy.stmem_anchors import make_anchor
    o=obs(tmp_path,label='T-shaped block')
    anchor=make_anchor(o,known_at=0.)
    assert anchor['semantic_direction_2d']['status']=='unknown'
    assert anchor['front_reference'] is None
