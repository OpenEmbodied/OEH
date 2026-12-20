"""Generic memory projection/image contracts, retained after task-native memory removal."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from oeh_policy.memory_context import spatial_context
from oeh_policy.teacher import image_items


def test_k4_resizes_original_dimensions_and_records_exact_visible_png(tmp_path):
    arrays = {'head':np.zeros((480,640,3),np.uint8)}
    _, meta = image_items(arrays,480,tmp_path,'k4',downsample_k=4)
    assert meta[0]['size'] == [160,120] and meta[0]['original_size'] == [640,480]
    assert Image.open(tmp_path/meta[0]['artifact']).size == (160,120)
    _, baseline = image_items(arrays,480,tmp_path,'k1')
    assert baseline[0]['size'] == [480,360]
    assert arrays['head'].shape == (480,640,3)
    for k in [0, -1, True, 1.5]:
        with pytest.raises(ValueError):image_items(arrays,480,tmp_path,'invalid',downsample_k=k)

def test_context_projection_bounds_archive_fields_and_keeps_bound_invisible_object():
    entities = [{'entity_id':f'id{i}', 'label':'button', 'description':'x'*2000,
                 'visibility':'visible' if i else 'out_of_view', 'age_s':i,
                 'geometry_provenance':{'large':'x'*10000}} for i in range(300)]
    original = copy.deepcopy(entities)
    snapshot = spatial_context({'entities':entities},max_entities=8,max_chars=4000,entity_ids=['id0'])
    assert len(snapshot['entities']) <= 8 and snapshot['entities'][0]['entity_id'] == 'id0'
    assert snapshot['omitted_entities'] >= 292 and len(json.dumps(snapshot)) <= 4000
    assert entities == original and 'geometry_provenance' not in json.dumps(snapshot)
