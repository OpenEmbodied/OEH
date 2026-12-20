"""Offline detector reuse cannot load depth or change the online mask path."""
from contextlib import nullcontext
import builtins
import sys
from types import SimpleNamespace

import numpy as np

from oeh_policy.perception.stmem_perception import DA3SAM3, SAM3Segmenter


def install_models(monkeypatch):
    calls = []

    class Tensor:
        def __init__(self, value): self.value = value
        def detach(self): return self
        def cpu(self): return self
        def numpy(self): return self.value

    class Processor:
        def __init__(self, model, confidence_threshold):
            self.model, self.confidence_threshold = model, confidence_threshold
        def set_image(self, image):
            calls.append(('image', np.asarray(image).copy()))
            return image
        def set_text_prompt(self, *, state, prompt):
            calls.append(('prompt', prompt))
            masks = [] if prompt == 'missing' else [Tensor(np.ones(np.asarray(state).shape[:2], bool))]
            return {'masks': masks, 'scores': [] if not masks else [.8]}

    def build(**kwargs):
        calls.append(('build', kwargs))
        return SimpleNamespace()

    torch = SimpleNamespace(inference_mode=nullcontext, bfloat16='bf16',
                            autocast=lambda **kw: nullcontext())
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'sam3.model_builder', SimpleNamespace(build_sam3_image_model=build))
    monkeypatch.setitem(sys.modules, 'sam3.model.sam3_image_processor', SimpleNamespace(Sam3Processor=Processor))
    return calls


def test_sam_only_does_not_import_or_construct_depth(monkeypatch):
    calls = install_models(monkeypatch)
    # A missing optional depth dependency must not prevent a SAM-only audit.
    monkeypatch.setitem(sys.modules, 'depth_anything_3.api', None)
    model = SAM3Segmenter({'sam3_checkpoint': '/pinned/sam.pt', 'device': 'cpu'})
    found = model.segment(np.zeros((6, 8, 3), np.uint8), ['missing', 'visible'])
    assert [d['label'] for d in found] == ['visible']
    assert found[0]['mask'].sum() == 48
    assert calls[0] == ('build', {'checkpoint_path': '/pinned/sam.pt', 'load_from_HF': False, 'device': 'cpu'})
    assert [c[1] for c in calls if c[0] == 'prompt'] == ['missing', 'visible']
    assert not hasattr(model, 'depth_model')
    assert model.last_segmentation_audit['confidence_threshold'] == .5


def test_online_inherits_exact_detector_and_preserves_depth_adapter(monkeypatch):
    calls = install_models(monkeypatch)
    depth = SimpleNamespace(model_name='da3metric-large')

    def load(path):
        calls.append(('depth', path))
        depth.to = lambda device: depth
        return depth

    monkeypatch.setitem(sys.modules, 'depth_anything_3.api', SimpleNamespace(
        DepthAnything3=SimpleNamespace(from_pretrained=load)))
    cfg = {'da3_checkpoint': '/pinned/metric', 'sam3_checkpoint': '/pinned/sam.pt',
           'device': 'cpu', 'mask_threshold': .6}
    model = DA3SAM3(cfg)
    assert calls[0] == ('depth', '/pinned/metric')
    assert model.depth_model is depth and model.cfg == cfg
    assert DA3SAM3.segment is SAM3Segmenter.segment
    found = model.segment(np.zeros((6, 8, 3), np.uint8), ['visible'])
    assert found[0]['confidence'] == .8
    assert model.last_segmentation_audit['confidence_threshold'] == .6


def test_online_import_side_effects_precede_depth_construction(monkeypatch):
    install_models(monkeypatch)
    order = []
    numeric_state = {'sam_import_setup': False}
    original = builtins.__import__

    def tracked(name, *args, **kwargs):
        if name in ('depth_anything_3.api', 'sam3.model_builder', 'sam3.model.sam3_image_processor'):
            order.append(name)
        if name == 'sam3.model_builder':
            numeric_state['sam_import_setup'] = True
        return original(name, *args, **kwargs)

    def load(path):
        # A global setup performed by a detector import must already be in effect
        # while the depth constructor runs, just as in the original DA3SAM3.
        assert order[:3] == ['depth_anything_3.api', 'sam3.model_builder', 'sam3.model.sam3_image_processor']
        assert numeric_state['sam_import_setup'] is True
        order.append('depth_construction')
        depth = SimpleNamespace(model_name='da3metric-large')
        depth.to = lambda device: depth
        return depth

    monkeypatch.setitem(sys.modules, 'depth_anything_3.api', SimpleNamespace(
        DepthAnything3=SimpleNamespace(from_pretrained=load)))
    monkeypatch.setattr(builtins, '__import__', tracked)
    DA3SAM3({'da3_checkpoint': '/pinned/metric', 'sam3_checkpoint': '/pinned/sam.pt', 'device': 'cpu'})
    assert order.index('sam3.model_builder') < order.index('depth_construction')
