"""Read-only inference provenance; never choose or change a numeric policy.

Optional diagnostics must not invalidate successful inference on a compatible
model/test adapter. Unknown fields stay null; this is not a determinism proof.
"""
from __future__ import annotations


def _get(call):
    try:
        return call()
    except Exception:
        return None


def capture_numeric_state(torch, depth_model=None, *, device=None):
    cuda = _get(lambda: bool(torch.cuda.is_available()))
    state = dict(schema='oeh.perception.numeric_state.v1',
        torch_version=_get(lambda: str(torch.__version__)),
        cuda_version=_get(lambda: torch.version.cuda),
        cuda_available=cuda,
        execution_device=str(device) if device is not None else None,
        cuda_matmul_allow_tf32=_get(lambda: bool(torch.backends.cuda.matmul.allow_tf32)),
        cudnn_allow_tf32=_get(lambda: bool(torch.backends.cudnn.allow_tf32)),
        float32_matmul_precision=_get(lambda: str(torch.get_float32_matmul_precision())),
        cudnn_benchmark=_get(lambda: bool(torch.backends.cudnn.benchmark)),
        cudnn_deterministic=_get(lambda: bool(torch.backends.cudnn.deterministic)),
        deterministic_algorithms=_get(lambda: bool(torch.are_deterministic_algorithms_enabled())),
        bf16_reduced_precision_reduction=_get(lambda: bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)),
        fp16_reduced_precision_reduction=_get(lambda: bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)),
        depth_wrapper_training=_get(lambda: bool(depth_model.training)),
        depth_network_training=_get(lambda: bool(depth_model.model.training)))
    if cuda and (device is None or str(device).startswith('cuda')):
        state.update(device_name=_get(lambda: str(torch.cuda.get_device_name(device))),
            device_capability=_get(lambda: list(torch.cuda.get_device_capability(device))),
            da3_api_expected_autocast_dtype=_get(lambda: 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'),
            autocast_dtype_source='derived_from_pinned_DA3_API_and_current_CUDA_BF16_support_not_observed_context')
    else:
        state.update(device_name=None, device_capability=None, da3_api_expected_autocast_dtype=None,
                     autocast_dtype_source='unavailable')
    return state
