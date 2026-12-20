"""Numeric provenance remains read-only and outside model/context inputs."""
import json
from types import SimpleNamespace

from oeh_policy.perception.multiview import digest
from oeh_policy.perception.numeric_state import capture_numeric_state


def torch_fixture():
    return SimpleNamespace(__version__='2.test',version=SimpleNamespace(cuda='12.test'),
        cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda device=None:'fixture',
            get_device_capability=lambda device=None:(12,0),is_bf16_supported=lambda:True),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True,
            allow_bf16_reduced_precision_reduction=True,allow_fp16_reduced_precision_reduction=True)),
            cudnn=SimpleNamespace(allow_tf32=True,benchmark=False,deterministic=False)),
        get_float32_matmul_precision=lambda:'high',are_deterministic_algorithms_enabled=lambda:False)


def test_numeric_state_records_global_flags_without_setting_them():
    torch=torch_fixture()
    model=SimpleNamespace(training=True,model=SimpleNamespace(training=False))
    first=capture_numeric_state(torch,model)
    assert first['cuda_matmul_allow_tf32'] is True
    assert first['depth_wrapper_training'] is True and first['depth_network_training'] is False
    assert first['da3_api_expected_autocast_dtype']=='bfloat16'
    assert first['autocast_dtype_source'].endswith('not_observed_context')
    assert first['device_capability']==[12,0]
    torch.backends.cuda.matmul.allow_tf32=False
    second=capture_numeric_state(torch,model)
    assert second['cuda_matmul_allow_tf32'] is False
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert digest(first)!=digest(second)
    json.dumps(second,allow_nan=False)


def test_optional_diagnostic_gaps_stay_unknown_and_do_not_fake_cuda_support():
    state=capture_numeric_state(SimpleNamespace())
    assert state['cuda_available'] is None
    assert state['cuda_matmul_allow_tf32'] is None
    assert state['depth_network_training'] is None
    assert state['da3_api_expected_autocast_dtype'] is None
    json.dumps(state,allow_nan=False)


def test_numeric_provenance_changes_execution_identity_without_depth_or_context_change(tmp_path):
    import numpy as np
    from test_multiview import FakeModels,capture
    from oeh_policy.perception.multiview import save_capture
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    models=FakeModels()
    models.torch=torch_fixture()
    from contextlib import nullcontext
    models.torch.inference_mode=nullcontext
    first=models.infer_capture(capture(),['charger'])
    models.torch.backends.cuda.matmul.allow_tf32=False
    second=models.infer_capture(capture(),['charger'])
    assert first['provenance']['inference_digest']==second['provenance']['inference_digest']
    assert first['provenance']['execution_digest']!=second['provenance']['execution_digest']
    assert np.array_equal(first['depth'],second['depth'])
    assert models.torch.backends.cuda.matmul.allow_tf32 is False
    cap=capture();path=tmp_path/'capture.npz';save_capture(path,cap)
    worker=PerceptionWorker({**models.cfg,'labels':['charger']},tmp_path/'worker',models)
    batch=worker.process(dict(operation='observe',input=str(path),time=.1,camera='cam_head',
        scene_frame_id=cap['capture_id'],frame_id='env_relative_world'))
    artifact=json.loads((tmp_path/'worker/frame-000000/multiview.json').read_text())
    assert artifact['numeric_state']['before']['cuda_matmul_allow_tf32'] is False
    assert 'numeric_state' not in json.dumps(batch)
    assert 'execution_digest' not in json.dumps(batch)
