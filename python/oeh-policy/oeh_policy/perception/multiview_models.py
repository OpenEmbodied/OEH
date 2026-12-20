"""Opt-in known-pose DA3 adapter. Heavy imports stay inside model initialization."""
from __future__ import annotations

import copy
import hashlib
import inspect
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from .multiview import CAMERAS, baseline_scale, digest, fuse_reference, manifest, prepare_views


def validate_multiview(value, reference):
    if not isinstance(value, dict):
        raise ValueError("stmem.multiview must be an object")
    cfg = copy.deepcopy(value)
    allowed = {"backend", "cameras", "reference", "fusion", "min_support", "min_baseline_m",
               "abs_tolerance_m", "rel_tolerance", "max_scale_spread", "checkpoint_sha256",
               "api_sha256", "source_revision", "config_sha256"}
    if cfg.keys() - allowed:
        raise ValueError("unknown multiview setting")
    if cfg.get("backend") != "da3_anyview":
        raise ValueError("only da3_anyview multiview backend is implemented")
    cameras = cfg.get("cameras")
    if (not isinstance(cameras, list) or not all(isinstance(c, str) for c in cameras)
            or len(cameras) not in (2, 3) or len(set(cameras)) != len(cameras)
            or not set(cameras) <= CAMERAS or reference not in cameras):
        raise ValueError("multiview requires 2/3 distinct cameras including stmem.camera")
    if cfg.get("reference", reference) != reference:
        raise ValueError("multiview reference must match stmem.camera")
    cfg["reference"] = reference
    cfg.setdefault("fusion", "diagnostic")
    if cfg["fusion"] not in ("diagnostic", "consistent_only"):
        raise ValueError("fusion must be diagnostic or consistent_only")
    cfg.setdefault("min_support", 1)
    if type(cfg["min_support"]) is not int or not 1 <= cfg["min_support"] < len(cameras):
        raise ValueError("invalid multiview min_support")
    for key, default, upper in (("min_baseline_m", .01, 1.), ("abs_tolerance_m", .015, .1),
                               ("rel_tolerance", .02, .2), ("max_scale_spread", .25, .5)):
        cfg.setdefault(key, default)
        if type(cfg[key]) not in (int, float) or not np.isfinite(cfg[key]) or not 0 < cfg[key] <= upper:
            raise ValueError(f"invalid multiview {key}")
    for key, length in (("checkpoint_sha256", 64), ("config_sha256", 64), ("api_sha256", 64), ("source_revision", 40)):
        if not isinstance(cfg.get(key), str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", cfg[key]):
            raise ValueError(f"multiview requires pinned {key}")
    return cfg


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_depth_model(cfg):
    from depth_anything_3.api import DepthAnything3
    mv = cfg["multiview"]
    checkpoint = Path(cfg["da3_checkpoint"])
    if not checkpoint.is_dir() or file_sha256(checkpoint / "model.safetensors") != mv["checkpoint_sha256"]:
        raise ValueError("multiview checkpoint hash mismatch")
    if file_sha256(checkpoint / "config.json") != mv["config_sha256"]:
        raise ValueError("multiview model config hash mismatch")
    if file_sha256(inspect.getfile(DepthAnything3)) != mv["api_sha256"]:
        raise ValueError("multiview DA3 API source hash mismatch")
    source = Path(inspect.getfile(DepthAnything3)).resolve().parents[2]
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    clean = subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD"], capture_output=True)
    if revision != mv["source_revision"] or clean.returncode:
        raise ValueError("multiview DA3 source revision/worktree mismatch")

    class KnownBaselineDA3(DepthAnything3):
        # The pinned API's Umeyama path requires noncollinear camera centers.
        # Known rotations already fix coordinates; only scale needs recovery.
        def _align_to_input_extrinsics_intrinsics(self, extrinsics, intrinsics, prediction,
                                                 align_to_input_ext_scale=True, **kwargs):
            if extrinsics is None or intrinsics is None or not align_to_input_ext_scale:
                raise ValueError("known-pose multiview requires calibrated K and extrinsics")
            known, k = extrinsics.numpy(), intrinsics.numpy()
            scale, self.scale_diagnostics = baseline_scale(prediction.extrinsics, known,
                min_baseline_m=mv["min_baseline_m"], max_relative_spread=mv["max_scale_spread"])
            prediction.depth = np.asarray(prediction.depth) * scale
            prediction.extrinsics, prediction.intrinsics = known[:, :3, :], k
            return prediction

    model = KnownBaselineDA3.from_pretrained(str(checkpoint)).to(cfg.get("device", "cuda"))
    if model.model_name not in {"da3-small", "da3-base", "da3-large", "da3-giant"}:
        raise ValueError("multiview requires any-view DA3, not metric/nested weights")
    return model


def infer_capture(models, capture, labels):
    mv = models.cfg["multiview"]
    if [v["camera"] for v in capture["views"]] != mv["cameras"]:
        raise ValueError("capture cameras/order differ from configured multiview contract")
    started = time.monotonic()
    views = prepare_views(capture, models.cfg.get("max_edge", 504))
    ext = np.stack([np.linalg.inv(v["world_from_camera"]) for v in views])
    # Reject geometric degeneracy before spending a GPU inference.
    baseline_scale(ext, ext, min_baseline_m=mv["min_baseline_m"], max_relative_spread=mv["max_scale_spread"])
    k = np.stack([v["K"] for v in views])
    from .numeric_state import capture_numeric_state
    numeric_before = capture_numeric_state(models.torch, models.depth_model, device=models.cfg.get('device', 'cuda'))
    with models.torch.inference_mode():
        prediction = models.depth_model.inference([v["image"] for v in views],
            intrinsics=k, extrinsics=ext, align_to_input_ext_scale=True,
            process_res=max(views[0]["image"].shape[:2]), process_res_method="upper_bound_resize",
            ref_view_strategy="first")
    shape = (len(views), *views[0]["image"].shape[:2])
    if (np.shape(prediction.depth) != shape or np.shape(prediction.intrinsics) != k.shape
            or not np.allclose(prediction.intrinsics, k, atol=1e-4, rtol=1e-5)
            or np.shape(prediction.extrinsics) != ext[:, :3].shape
            or not np.allclose(prediction.extrinsics, ext[:, :3], atol=1e-4, rtol=1e-5)):
        raise ValueError("DA3 changed the explicit pixel lattice or public calibration")
    confidence = getattr(prediction, "conf", None)
    if confidence is not None and np.shape(confidence) != shape:
        raise ValueError("unaligned multiview confidence")
    for i, view in enumerate(views):
        depth = np.asarray(prediction.depth[i], float).copy()
        valid = np.isfinite(depth) & (depth > 0) & (depth < 20)
        view["raw_confidence"] = np.asarray(confidence[i], float) if confidence is not None else np.full(depth.shape, np.nan)
        if confidence is not None:
            valid &= np.isfinite(view["raw_confidence"])
        if not valid.any():
            raise ValueError("multiview view has no valid metric depth")
        depth[~valid] = np.nan
        view["depth"] = depth
    reference = mv["cameras"].index(mv["reference"])
    depth, support, quality = fuse_reference(views, reference, mode=mv["fusion"],
        min_support=mv["min_support"], abs_tolerance_m=mv["abs_tolerance_m"], rel_tolerance=mv["rel_tolerance"])
    ref = views[reference]
    detections = models.segment(ref["image"], labels)
    numeric_after = capture_numeric_state(models.torch, models.depth_model, device=models.cfg.get('device', 'cuda'))
    identity = {"backend": mv["backend"], "model_name": models.depth_model.model_name,
                **{key: mv[key] for key in ("checkpoint_sha256", "config_sha256", "source_revision", "api_sha256")}}
    provenance = {"capture_id": capture["capture_id"], "cameras": mv["cameras"],
                  "reference": mv["reference"], "model": identity,
                  "capture_digest": digest(manifest(capture)),
                  "inference_digest": digest({"capture": manifest(capture), "settings": mv,
                                               "max_edge": models.cfg.get("max_edge", 504), "labels": labels}),
                  "scale": models.depth_model.scale_diagnostics, "quality": quality,
                  "duration_s": time.monotonic() - started}
    # Keep request identity stable; execution identity additionally distinguishes
    # hidden process-global numeric conditions such as SAM3 import's TF32 setup.
    # This is read-only artifact provenance, never a numeric-policy setter or an
    # extra dense/static payload in the LLM's compact observation context.
    provenance['numeric_state'] = {'before': numeric_before, 'after': numeric_after,
        'stable': numeric_before == numeric_after, 'scope': 'read_only_not_a_determinism_or_accuracy_certificate'}
    provenance['execution_digest'] = digest({'inference_digest': provenance['inference_digest'],
                                            'numeric_state_before': numeric_before})
    return {"image": ref["image"], "depth": depth, "K": ref["K"], "detections": detections,
            "views": views, "support": support, "provenance": provenance,
            "segmentation_audit": getattr(models, "last_segmentation_audit", {})}


def save_result(path, result, *, compressed=False):
    """Array-only wire format; no pickle/object arrays and no dense JSON context."""
    import json
    arrays = {k: result[k] for k in ("image", "depth", "K", "support")}
    arrays.update(labels=np.asarray([d["label"] for d in result["detections"]], dtype=str),
                  scores=np.asarray([d["confidence"] for d in result["detections"]]),
                  masks=np.asarray([d["mask"] for d in result["detections"]], dtype=bool))
    metadata = {"provenance": result["provenance"], "views": [],
                "segmentation_audit": result.get("segmentation_audit", {}),
                "detection_labels": [d.get('label_candidates', []) for d in result['detections']]}
    for i, view in enumerate(result["views"]):
        metadata["views"].append({k: view[k] for k in ("camera", "pixel_from_original", "original_shape")})
        for key in ("image", "depth", "K", "world_from_camera", "raw_confidence"):
            arrays[f"view_{i}_{key}"] = view[key]
    writer = np.savez_compressed if compressed else np.savez
    writer(path, metadata=json.dumps(metadata, allow_nan=False), **arrays)


def load_result(path):
    import json
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        result = {key: data[key] for key in ("image", "depth", "K", "support")}
        result["provenance"] = meta["provenance"]
        result["segmentation_audit"] = meta.get("segmentation_audit", {})
        result["views"] = [{**v, **{key: data[f"view_{i}_{key}"] for key in
            ("image", "depth", "K", "world_from_camera", "raw_confidence")}} for i, v in enumerate(meta["views"])]
        result["detections"] = [{"label": str(label), "confidence": float(score), "mask": mask}
            for label, score, mask in zip(data["labels"], data["scores"], data["masks"])]
    for detection, candidates in zip(result['detections'], meta.get('detection_labels', [])):
        detection['label_candidates'] = candidates
    return result
