"""Model-visible image dimensions and opt-in frozen configuration."""
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from oeh_policy.contracts import validate_review
from oeh_policy.teacher import image_items


def test_k4_is_applied_to_original_rgb_without_mutating_source(tmp_path):
    rgb = np.full((480,640,3),127,np.uint8)
    items, metadata = image_items({'head':rgb},480,tmp_path,'four',downsample_k=4)
    meta=metadata[0]
    assert meta['original_size']==[640,480] and meta['size']==[160,120]
    assert Image.open(tmp_path/meta['artifact']).size==(160,120)
    assert items[0]['image_url'].startswith('data:image/png;base64,')
    assert rgb.shape==(480,640,3)
    _, old = image_items({'head':rgb},480,tmp_path,'original')
    assert old[0]['size']==[480,360]


@pytest.mark.parametrize('k',[0,-1,True,1.5])
def test_invalid_downsampling_is_rejected_before_use(k):
    template=json.loads((Path(__file__).parents[1]/'examples/openwam-review.template.json').read_text())
    review=copy.deepcopy(template['review'])
    assert 'image_downsample_k' not in validate_review(review)['teacher']
    review['teacher']['image_downsample_k']=k
    with pytest.raises(ValueError,match='image_downsample_k'):
        validate_review(review)
