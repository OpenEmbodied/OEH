"""Resident DA3 + SAM3 worker (separate Python/CUDA environment from the policy).

JSONL stdin/stdout protocol; model logs go to stderr. Input is RGB + calibrated
camera geometry only. No depth sensor, reward, object pose or task stage inputs.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from PIL import Image

from oeh_policy.perception.memory_evidence_definition import MemoryLLMContractError  # the refusal of a model-call request (F7b)
from oeh_policy.perception.stmem_geometry import backproject, fit_box, pattern


class SAM3Segmenter:
    """The same RGB-only detector, usable without loading a depth model.

    Offline camera-coverage audits call this adapter directly. Online DA3SAM3
    inherits its exact segmentation path; neither adds model calls or labels.
    """
    def __init__(self, cfg):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch, self.cfg = torch, cfg
        model = build_sam3_image_model(checkpoint_path=cfg["sam3_checkpoint"], load_from_HF=False, device=cfg.get("device", "cuda"))
        self.segmenter = Sam3Processor(model, confidence_threshold=cfg.get("mask_threshold", .5))

    def segment(self, rgb, labels):
        image = Image.fromarray(rgb)
        with self.torch.inference_mode():
            # SAM3 mixes BF16 encoder activations with FP32 weights; autocast aligns them.
            with self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16,
                                     enabled=str(self.cfg.get("device", "cuda")).startswith("cuda")):
                state = self.segmenter.set_image(image)
                confidence_audits = []
                from .segmentation_audit import observe_confidence_filter, retain_masks
                def proposals():
                    # Filter one label at a time; diagnostics must not retain all
                    # discarded dense masks across detector prompts.
                    for label in labels:
                        with observe_confidence_filter(self.segmenter.model, self.segmenter.confidence_threshold) as audit:
                            output = self.segmenter.set_text_prompt(state=state, prompt=label)
                        confidence_audits.append({'label': label, **audit})
                        yield (label, [m.detach().cpu().numpy() for m in output['masks']],
                               [float(s) for s in output['scores']])
                detections, self.last_segmentation_audit = retain_masks(
                    proposals(), rgb.shape[:2], confidence_threshold=self.cfg.get('mask_threshold', .5))
                self.last_segmentation_audit['confidence_filter'] = confidence_audits
                if all(a['status'] == 'observed' for a in confidence_audits):
                    for key in ('pre_confidence_candidates', 'confidence_rejected'):
                        self.last_segmentation_audit[key] = sum(a[key] for a in confidence_audits)
        return detections


class DA3SAM3(SAM3Segmenter):
    def __init__(self, cfg):
        if cfg.get("multiview"):
            from .multiview_models import validate_multiview
            cfg = {**cfg, "multiview": validate_multiview(cfg["multiview"], cfg["multiview"].get("reference", "cam_head"))}
        # Preserve the original dependency-import order BEFORE depth construction.
        # SAM3's builder can configure process-wide CUDA numeric flags on import;
        # deferring it until super().__init__ changes the depth initialization
        # environment even though the segmentation method itself is identical.
        import torch
        from depth_anything_3.api import DepthAnything3
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if cfg.get("multiview"):
            from .multiview_models import load_depth_model
            self.depth_model = load_depth_model(cfg)
        else:
            self.depth_model = DepthAnything3.from_pretrained(cfg["da3_checkpoint"]).to(cfg.get("device", "cuda"))
        if not cfg.get("multiview") and self.depth_model.model_name != "da3metric-large":
            raise ValueError("this adapter's scale conversion requires DA3METRIC-LARGE")
        super().__init__(cfg)

    def infer(self, rgb, K, labels):
        if self.cfg.get("multiview"):
            raise ValueError("multiview models require infer_capture; no single-view fallback")
        # Run both models on the SAME explicit resize. DA3's internal rounding is
        # eliminated by using multiples of 14 with process_res equal to the long edge.
        h, w = rgb.shape[:2]
        scale = min(1., self.cfg.get("max_edge", 504)/max(h, w))
        nw, nh = max(14, round(w*scale/14)*14), max(14, round(h*scale/14)*14)
        image = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        k = np.asarray(K, float).copy()
        k[0] *= nw/w
        k[1] *= nh/h
        with self.torch.inference_mode():
            prediction = self.depth_model.inference([np.asarray(image)], process_res=max(nw, nh))
            depth = np.asarray(prediction.depth[0], float)
            if depth.shape != (nh, nw):
                raise ValueError("DA3 changed the explicit input lattice; refusing mask/depth misalignment")
            # Official DA3METRIC convention: focal * network depth / 300.
            depth = depth * float((k[0, 0]+k[1, 1])/2) / 300.
            if prediction.conf is not None:
                confidence = np.asarray(prediction.conf[0]).squeeze()
                if confidence.shape != depth.shape:
                    raise ValueError("unaligned DA3 confidence output")
                finite = np.isfinite(confidence)
                if finite.any():
                    threshold = np.quantile(confidence[finite], .1)
                    depth[~finite | (confidence < threshold)] = np.nan
            detections = self.segment(np.asarray(image), labels)
        return np.asarray(image), depth, k, detections

    def infer_capture(self, capture, labels):
        from .multiview_models import infer_capture
        return infer_capture(self, capture, labels)


class PerceptionWorker:
    def __init__(self, cfg, directory, models=None, semantic=None, entity_client_factory=None):
        if cfg.get("multiview"):
            from .multiview_models import validate_multiview
            cfg = {**cfg, "multiview": validate_multiview(cfg["multiview"], cfg.get("camera", cfg["multiview"].get("reference", "cam_head")))}
        self.cfg, self.directory = cfg, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if cfg.get('perception_policy','foundation-models')!='foundation-models':
            raise ValueError('only foundation-models perception is implemented; other strategies are research plans')
        from oeh_policy.perception.stmem_inference import RemoteModels
        self.models=models if models is not None else (RemoteModels(cfg) if cfg.get('inference_socket') else DA3SAM3(cfg))
        self.labels=list(cfg.get('labels',[]))
        if not self.labels:raise ValueError('foundation-models requires explicit detector concepts; no LLM discovery fallback')
        self.frames=0;self.last_measurement_time=None
        self.semantic=self.descriptions=self.confirmations=None

    def close(self):
        pass  # This worker owns no LLM client, thread, subscription session or auth state.

    def visibility(self, depth, K, world_from_camera, entity_priors):
        """Conservative visibility of last observed centers, not proof of deletion.

        Projection outside the image => out_of_view. A closer measured surface
        suggests occlusion; remaining missed detections stay unknown.
        """
        camera_from_world = np.linalg.inv(world_from_camera)
        statuses = {}
        for eid, entity in entity_priors.items():
            point = camera_from_world @ np.r_[entity["state"]["box"]["center"], 1.]
            pixel = K @ point[:3]
            if point[2] <= 0:
                statuses[eid] = "out_of_view"
                continue
            u, v = pixel[:2]/pixel[2]
            if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
                statuses[eid] = "out_of_view"
                continue
            surface = depth[int(v), int(u)]
            margin = .05 + max(entity["state"]["box"]["dimensions"])/2
            statuses[eid] = "occluded" if np.isfinite(surface) and surface > 0 and surface < point[2]-margin else "unknown"
        return statuses

    def process(self, request):
        if request.get('llm_request') is not None:
            raise MemoryLLMContractError('Memory cannot ask the LLM for reviews; primary LLM corrections must use memory_update')
        if request.get("operation") == "close":
            self.close()
            return {"closed":True}
        if request.get("operation", "observe") != "observe":
            raise ValueError("perception accepts observe/close only; query and update belong to memory")
        started = time.monotonic()
        frame_index = self.frames
        self.frames += 1
        if self.last_measurement_time is not None and frame_index % self.cfg.get("perception_every",1):
            return {"schema":"oeh.perception.observation_batch.v1", "status":"cached",
                    "sample_index":frame_index, "time":request["time"], "observations":[],
                    "duration_s":time.monotonic()-started, "semantic_status":"not_updated",
                    "measurement_time":self.last_measurement_time}
        multiview = None
        if self.cfg.get("multiview"):
            from .multiview import load_capture, manifest
            capture = load_capture(request["input"])
            if capture["capture_id"] != request.get("scene_frame_id") or capture["sim_time_s"] != request["time"]:
                raise ValueError("perception request/capture mismatch")
            if request["camera"] != self.cfg["multiview"]["reference"]:
                raise ValueError("perception reference camera mismatch")
            view = next(v for v in capture["views"] if v["camera"] == request["camera"])
            rgb, k, t = view["rgb"], np.asarray(view["calibration"]["K"]), np.asarray(view["calibration"]["world_from_camera"])
        else:
            with np.load(request["input"], allow_pickle=False) as data:
                rgb, k, t = data["rgb"], data["K"], data["world_from_camera"]
        directory = self.directory / f"frame-{frame_index:06d}"
        directory.mkdir()
        image_path = directory / "rgb.png"
        Image.fromarray(rgb).save(image_path)
        if self.cfg.get("multiview"):
            from .multiview_models import save_result
            from .errors import MetricScaleUnavailable
            # Archive the public capture even when metric scale is rejected.
            (directory / "capture.json").write_text(json.dumps(manifest(capture), allow_nan=False))
            for view in capture["views"]:
                Image.fromarray(view["rgb"]).save(directory / (view["camera"] + ".png"))
            try:
                multiview = self.models.infer_capture(capture, self.labels)
            except MetricScaleUnavailable as exc:
                rejection = {"code":exc.code, "diagnostics":exc.diagnostics,
                             "capture_id":capture["capture_id"], "time":request["time"]}
                (directory / "geometry-unavailable.json").write_text(json.dumps(rejection, allow_nan=False))
                return {"schema":"oeh.perception.observation_batch.v1", "status":"geometry_unavailable",
                    "time":request["time"], "sample_index":frame_index, "camera":request["camera"],
                    "observations":[], "duration_s":time.monotonic()-started,
                    "semantic_status":"not_updated", "semantic_calls":[],
                    "multiview_status":{"status":"geometry_unavailable", "reason":exc.code,
                        "capture_id":capture["capture_id"], "measurement_time":request["time"],
                        "last_valid_geometry_time":self.last_measurement_time,
                        "fresh_geometry":False, "rgb_available":True,
                        "cameras":self.cfg["multiview"]["cameras"]}}
            image, depth, k, detections = (multiview[key] for key in ("image", "depth", "K", "detections"))
            save_result(directory / "multiview.npz", multiview, compressed=True)
            (directory / "multiview.json").write_text(json.dumps(multiview["provenance"], allow_nan=False))
        else:
            image, depth, k, detections = self.models.infer(rgb, k, self.labels)
        depth_source = "DA3-anyview-known-baseline" if multiview else "DA3METRIC-LARGE"
        Image.fromarray(image).save(directory / "processed_rgb.png")
        np.save(directory / "depth.npy", depth)
        (directory / "calibration.json").write_text(json.dumps({"K_processed": k.tolist(),
            "world_from_camera": t.tolist(), "processed_rgb_shape": list(image.shape),
            "frame_id": request["frame_id"], "camera": request["camera"], "time": request["time"],
            "scene_frame_id":request.get("scene_frame_id"),"sim_time_s":request.get("sim_time_s"),
            "units": "m", "convention": "opencv", "depth_source": depth_source}), encoding="utf-8")
        # Exact affine comes from preprocessing, never inferred from output sizes
        # for multiview (which may have cropped as well as resized).
        affine = (next(v for v in multiview['views'] if v['camera'] == request['camera'])['pixel_from_original']
                  if multiview else [[image.shape[1]/rgb.shape[1], 0, 0],
                                     [0, image.shape[0]/rgb.shape[0], 0], [0, 0, 1]])
        calibration_file = directory / 'calibration.json'
        calibration = json.loads(calibration_file.read_text())
        calibration.update(pixel_from_original=affine, original_shape=list(rgb.shape[:2]),
                           bbox_2d_space='processed_image_pixel_edges')
        calibration_file.write_text(json.dumps(calibration, allow_nan=False))
        segmentation = ((multiview.get('segmentation_audit') or {}) if multiview else
                        getattr(self.models, 'last_segmentation_audit', {}))
        geometry_audit = {'segmentation': segmentation, 'max_objects': self.cfg.get('max_objects', 24),
                          'detections': len(detections), 'object_limit_skipped': max(0, len(detections)-self.cfg.get('max_objects', 24)),
                          'geometry_rejections': [], 'published': 0}
        observations = []
        for i, detection in enumerate(detections[:self.cfg.get("max_objects", 24)]):
            mask = detection["mask"]
            geometry_stage = "mask_interior"
            try:
                from scipy.ndimage import binary_erosion
                interior = binary_erosion(mask)
                selected = interior if interior.sum() >= max(8, mask.sum()*.5) else mask
                geometry_stage = 'backprojection'
                points, retained = backproject(depth, selected, k, t)
                geometry_stage = 'box_fit'
                box = fit_box(points)
                geometry_stage = 'appearance_pattern'
                bounds, crop, feature = pattern(image, mask)
            except ValueError as exc:
                geometry_audit['geometry_rejections'].append({'instance': i, 'label': detection['label'],
                    'stage': geometry_stage, 'error_type': type(exc).__name__})
                continue
            from .pixel_coordinates import original_bbox
            pixel_geometry = original_bbox(bounds, affine, rgb.shape[:2])
            pixel_geometry.update(camera=request['camera'], observed_at=request['time'],
                                  scene_frame_id=request.get('scene_frame_id'))
            crop_path = directory / f"object-{i:03d}.png"
            Image.fromarray(crop).save(crop_path)  # masked texture exemplar for ReID
            x0,y0,x1,y1 = bounds
            bbox_crop_path = directory / f"object-{i:03d}-bbox.png"
            Image.fromarray(image[y0:y1,x0:x1]).save(bbox_crop_path)
            np.savez_compressed(directory / f"object-{i:03d}.npz", mask=mask, points=points)
            mask_path = directory / f"object-{i:03d}-mask.png"
            Image.fromarray(mask.astype(np.uint8)*255).save(mask_path)
            edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
            observations.append({"label": detection["label"], "confidence": detection["confidence"]*retained,
                                 "completeness": "occluded" if edge else "unknown", "boundary_truncated":edge,"frontality": 0.,
                                 "description": "", "box": box, "bbox_2d": bounds, "pixel_geometry": pixel_geometry, "image_size": [image.shape[1],image.shape[0]], "feature": feature,
                                 "crop_path": str(crop_path), "bbox_crop_path": str(bbox_crop_path), "mask_path": str(mask_path), "sample_index": frame_index, "time": request["time"], "frame_id": request["frame_id"],
                                 "scene_frame_id":request.get("scene_frame_id"),"sim_time_s":request.get("sim_time_s"),
                                 "geometry_path": str(directory / f"object-{i:03d}.npz"),
                                 "calibration_path": str(directory / "calibration.json"),
                                 "camera": request["camera"], "position_uncertainty_m": .05,
                                 "geometry_provenance":{"depth":depth_source, "mask":"SAM3",
                                     "sample_index":frame_index, "lattice":list(image.shape),
                                     "frame_id":request["frame_id"], "calibration":"same-sample K_processed/world_from_camera",
                                     "projection":"p_world=R_camera@(depth*K^-1*[u,v,1])+t_camera",
                                     "fit":box.get("fit"), "extent":"visible_surface"},
                                 "orientation_ambiguous": True, "source": "da3_anyview_sam3" if multiview else "da3metric_sam3"})
            if len(detection.get('label_candidates', [])) > 1:
                observations[-1]['detector_label_candidates'] = detection['label_candidates']
            if multiview:
                # Keep dense arrays and complete model/processing manifests on
                # disk; only decision-relevant diagnostics enter entity history.
                supported = multiview["support"][mask] >= self.cfg["multiview"]["min_support"]
                observations[-1]["geometry_provenance"]["multiview"] = {
                    "capture_id": capture["capture_id"], "cameras": self.cfg["multiview"]["cameras"],
                    "fusion": self.cfg["multiview"]["fusion"],
                    "mask_supported_fraction": float(supported.mean()),
                    "accuracy": "uncalibrated", "uncertainty_m_is_tracking_heuristic": True,
                    "manifest_path": str(directory / "multiview.json")}
        geometry_audit['published'] = len(observations)
        (directory / 'detection-audit.json').write_text(json.dumps(geometry_audit, allow_nan=False))
        for obs in observations:obs.setdefault("observation_id",uuid.uuid4().hex)
        self.last_measurement_time = request["time"]
        return {**({"multiview_status": {
                    "status":"ok", "fresh_geometry":True,
                    "capture_id": capture["capture_id"], "measurement_time": request["time"],
                    "cameras": self.cfg["multiview"]["cameras"],
                    **{key: multiview["provenance"]["quality"][key] for key in
                       ("mode", "supported_fraction", "conflict_fraction", "output_fraction", "accuracy")}
                  }} if multiview else {}),
                "schema":"oeh.perception.observation_batch.v1", "status":"ok",
                "time":request["time"], "sample_index":frame_index, "camera":request["camera"],
                "observations":observations, "processed_rgb_path":str(directory / "processed_rgb.png"),
                "visibility":self.visibility(depth, k, t, request.get("entity_priors", {})),
                "duration_s":time.monotonic()-started,
                "semantic_status":"unannotated_primary_llm_only", "semantic_calls":[]}



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    protocol = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        worker = PerceptionWorker(cfg,args.output)
        # Foundation models warm up without creating any LLM transport.
        if not cfg.get("inference_socket") and not cfg.get("multiview"):
            worker.models.infer(np.zeros((378, 504, 3), dtype=np.uint8),
                                np.array([[300.,0,252.],[0,300.,189.],[0,0,1.]]), ["object"])
    print(json.dumps({"ready": True}), file=protocol, flush=True)
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    result = worker.process(request)
                response = {"id": request["id"], "result": result}
            except Exception as exc:
                response = {"id": locals().get("request", {}).get("id"), "error": type(exc).__name__+": "+str(exc)[:300]}
            print(json.dumps(response, allow_nan=False), file=protocol, flush=True)

    finally:
        worker.close()


if __name__ == "__main__":
    main()
