"""Opt-in cached public geometry: bounded CPU computation, never motion or inference.

Input depth is a *prediction*. A returned point is neither a verified semantic
correspondence, functional landmark, TCP, collision certificate nor error bound.

Provider of the Service Definition `scene.geometry_query`
(oeh_policy.perception.geometry_query_definition), row
`perception.public_geometry_query`. Function form (docs/plugin-protocol.md R1.8):
`enabled`, `validate_config`, `validate_row`, `query_schema`, `query_geometry`.
Context reaches this module through the host (D11); the query code is unchanged.
The row's switch is the flat key: active exactly when `review.query_geometry` is
true. It lowers to no key; `plugins.composed` records a composed row.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from pathlib import Path
from collections import OrderedDict
from collections.abc import Mapping
import asyncio

import numpy as np

from .geometry_query_definition import ROW, SERVICE


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
SAMPLING = dict(name="nearest_even_center_plus_complete5x5_patch.v1", radius=2,
                positive_optical_z_limit_m=20., maximum_patch_depth_range_m=.02,
                point_depth="center_pixel_prediction; no median substitution or hole filling",
                spread="local5x5 statistics; not a confidence interval or accuracy guarantee",
                invalid="outside original/mapped grid, incomplete/invalid patch or range>.02m gives NA")
VIEW_FIELDS = {"camera", "original_shape", "depth", "K", "world_from_camera", "pixel_from_original"}

PROTOCOL = "oeh.public_geometry_query.v1"


def enabled(cfg):
    # The row's switch as well (D11): the host asks it of any configuration, so an absent or malformed review block is off.
    # For a mapping with a mapping (or no) review block it is the predicate the Consumers always read.
    review = cfg.get("review", {}) if isinstance(cfg, Mapping) else None
    return isinstance(review, Mapping) and review.get("query_geometry", False) is True


def validate_config(cfg):
    value = cfg.get("review", {}).get("query_geometry", False)
    if type(value) is not bool:
        raise ValueError("review.query_geometry must be boolean")
    if value and (cfg.get("mode") != "planner" or cfg.get("benchmark", "robodojo") != "robodojo"
                  or not cfg.get("stmem")):
        raise ValueError("query_geometry requires RoboDojo planner with STMem")
    # Do not insert defaults or mutate configuration identity.
    if value:
        # The Consumers reach this module through the host (scene.geometry_query, D11): with the query offered, a registry
        # without its row, or a row that breaks the definition, is refused here, before start, not at the first turn.
        from .. import plugins
        from .geometry_query_definition import default
        try:
            default(plugins.HOST)
        except LookupError as error:
            raise ValueError(f"review.query_geometry is true: {error}") from None


def _row(cfg):
    spec = cfg.get("plugins") if isinstance(cfg, Mapping) else None
    rows = [row for row in (spec.get("rows", []) if isinstance(spec, Mapping) else [])
            if isinstance(row, Mapping) and row.get("id") == ROW]
    return rows[-1] if rows else None


def validate_row(cfg):
    """The row's validator: a composed row records the geometry query, so the flat key must offer it; a disabled row while
    the flat key offers it would leave the tool without its Provider. No row, nothing checked (runs before validate_review,
    on the configuration as given)."""
    row = _row(cfg)
    if row is None:
        return
    on = enabled(cfg)
    if row.get("disabled") and on:
        raise ValueError(f"plugin {ROW} provides {SERVICE}, which review.query_geometry offers: a composition cannot leave "
                         f"it without its Provider; drop the disabled row")
    if not row.get("disabled") and not on:
        raise ValueError(f"plugin {ROW} records the geometry query, but review.query_geometry is not true: set it, or drop "
                         f"the row")


def query_schema():
    return {"type": "object", "additionalProperties": False, "properties": {
        "kind": {"type": "string", "enum": ["query_geometry"]},
        **{key: {"type": "string", "minLength": 1, "maxLength": 128}
           for key in ("request_id", "observation_id", "scene_frame_id", "query_id")},
        "reason": {"type": "string", "minLength": 1, "maxLength": 800},
        "points": {"type": "array", "minItems": 1, "maxItems": 4, "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"camera": {"type": "string", "enum": list(CAMERAS)},
                "pixel": {"type": "array", "minItems": 2, "maxItems": 2,
                          "items": {"type": "number"}}}, "required": ["camera", "pixel"]}}},
        "required": ["kind", "request_id", "observation_id", "scene_frame_id", "query_id", "reason", "points"]}


def validate_request(value):
    expected = set(query_schema()["required"])
    if not isinstance(value, dict) or set(value) != expected or value["kind"] != "query_geometry":
        raise ValueError("Exact query_geometry fields required; no file paths or supplied calibration")
    for key in expected - {"kind", "points"}:
        if (not isinstance(value[key], str) or not value[key].strip()
                or not 1 <= len(value[key]) <= (800 if key == "reason" else 128)):
            raise ValueError("Invalid geometry query " + key)
    points = value["points"]
    if not isinstance(points, list) or not 1 <= len(points) <= 4:
        raise ValueError("One to four original-image points required")
    for point in points:
        if not isinstance(point, dict) or set(point) != {"camera", "pixel"} or point["camera"] not in CAMERAS:
            raise ValueError("Explicit public camera and original RGB pixel required")
        pixel = point["pixel"]
        if (not isinstance(pixel, list) or len(pixel) != 2
                or any(type(x) not in (int, float) or not np.isfinite(x) for x in pixel)):
            raise ValueError("Two finite original RGB pixel coordinates required")


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def text(value, label):
    if not isinstance(value, str) or not value.strip() or value.strip().casefold() in {"unknown", "none", "null"}:
        raise ValueError("Known public identity required: "+label)
    return value


def sha(value, label):
    text(value,label)
    if len(value)!=64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("SHA256 required: "+label)


def matrix(value, shape, name):
    array=np.array(value,dtype=float,copy=True)
    if array.shape!=shape or not np.isfinite(array).all():
        raise ValueError("Invalid public "+name)
    return array


@dataclass(frozen=True)
class View:
    camera: str
    original_shape: tuple[int,int]
    depth: np.ndarray
    K: np.ndarray
    world_from_camera: np.ndarray
    pixel_from_original: np.ndarray

    @staticmethod
    def create(value):
        if set(value)!=VIEW_FIELDS or value["camera"] not in CAMERAS:
            raise ValueError("Only allowlisted public prediction view fields are accepted")
        shape=value["original_shape"]
        if not isinstance(shape,(list,tuple)) or len(shape)!=2 or any(type(x) is not int or x<1 for x in shape):
            raise ValueError("Original RGB shape required")
        depth=np.array(value["depth"],dtype=float,copy=True)
        if depth.ndim!=2 or min(depth.shape)<5:
            raise ValueError("Expected camera optical-Z depth grid")
        K=matrix(value["K"],(3,3),"K")
        if K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1],atol=1e-12,rtol=0) or abs(np.linalg.det(K))<1e-12:
            raise ValueError("Metric pinhole K required")
        T=matrix(value["world_from_camera"],(4,4),"OpenCV camera-to-world pose")
        if (not np.allclose(T[3],[0,0,0,1],atol=1e-12,rtol=0)
                or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5,rtol=0)
                or not np.isclose(np.linalg.det(T[:3,:3]),1.,atol=1e-5,rtol=0)):
            raise ValueError("Proper rigid public camera pose required")
        A=matrix(value["pixel_from_original"],(3,3),"pixel affine")
        if not np.allclose(A[2],[0,0,1],atol=1e-12,rtol=0) or abs(np.linalg.det(A))<1e-12:
            raise ValueError("Explicit invertible affine required; no projective/shape-ratio guess")
        for array in (depth,K,T,A):array.setflags(write=False)
        return View(value["camera"],tuple(shape),depth,K,T,A)



def projection(point,view):
    point_camera=np.linalg.solve(view.world_from_camera,np.r_[point,1])[:3]
    if point_camera[2]<=0:
        return dict(status="behind_camera",comparison_is="prediction_to_prediction_not_verified_visibility")
    pixel=view.K@point_camera
    processed=pixel[:2]/pixel[2]
    original=(np.linalg.inv(view.pixel_from_original)@np.r_[processed,1])[:2]
    result=dict(original_pixel=original.tolist(),projected_optical_z_m=float(point_camera[2]),
                comparison_is="prediction_to_prediction_not_verified_correspondence_or_visibility")
    h,w=view.original_shape
    if not(0<=original[0]<w and 0<=original[1]<h):
        return dict(**result,status="outside_original_image",other_predicted_z_m=None,signed_z_difference_m=None)
    u,v=np.rint(processed).astype(int)
    if not(0<=v<view.depth.shape[0]and 0<=u<view.depth.shape[1]):
        return dict(**result,status="outside_processed_depth",other_predicted_z_m=None,signed_z_difference_m=None)
    observed=view.depth[v,u]
    if not np.isfinite(observed)or not 0<observed<20:
        return dict(**result,status="other_predicted_depth_unavailable",other_predicted_z_m=None,signed_z_difference_m=None)
    return dict(**result,status="inside_image_predicted_depth_comparison",other_predicted_z_m=float(observed),
                signed_z_difference_m=float(point_camera[2]-observed))


def one_point(snapshot,request):
    if not isinstance(request,dict)or set(request)!={"camera","pixel"}or request["camera"]not in CAMERAS:
        raise ValueError("Point requires one known camera and original-image pixel")
    camera=request["camera"];pixel=request["pixel"]
    if (not isinstance(pixel,(list,tuple))or len(pixel)!=2
            or any(isinstance(v,bool)or not isinstance(v,(int,float))for v in pixel)
            or not np.isfinite(pixel).all()):
        raise ValueError("Two finite original RGB pixel coordinates required")
    result=dict(camera=camera,requested_original_pixel=list(pixel),predicted_surface_point_world_m=None,
                semantic_identity="unverified",functional_pose=None,TCP=None)
    if camera not in snapshot.views:return dict(**result,status="camera_view_missing")
    view=snapshot.views[camera];h,w=view.original_shape
    if not(0<=pixel[0]<w and 0<=pixel[1]<h):return dict(**result,status="outside_original_image")
    mapped=(view.pixel_from_original@np.r_[pixel,1])[:2]
    u,v=np.rint(mapped).astype(int);r=SAMPLING["radius"]
    if not(r<=u<view.depth.shape[1]-r and r<=v<view.depth.shape[0]-r):
        return dict(**result,status="incomplete_depth_patch")
    selected=view.depth[v-r:v+r+1,u-r:u+r+1]
    valid=np.isfinite(selected)&(selected>0)&(selected<SAMPLING["positive_optical_z_limit_m"])
    result.update(sampled_processed_pixel=[int(u),int(v)],patch_pixels=int(selected.size),valid_patch_pixels=int(valid.sum()),
                  sampled_original_pixel=(np.linalg.inv(view.pixel_from_original)@np.array([u,v,1]))[:2].tolist())
    if not valid.all():return dict(**result,status="invalid_depth_patch")
    result["local_depth_statistics_m"]=dict(min=float(selected.min()),max=float(selected.max()),
        p05=float(np.quantile(selected,.05)),p50=float(np.median(selected)),p95=float(np.quantile(selected,.95)),
        depth_range=float(np.ptp(selected)),scope="local predicted patch variation, not confidence interval")
    if np.ptp(selected)>SAMPLING["maximum_patch_depth_range_m"]:
        return dict(**result,status="discontinuous_depth_patch")
    z=float(view.depth[v,u]);ray=np.linalg.solve(view.K,np.array([u,v,1]))
    point=view.world_from_camera[:3,:3]@(ray*z)+view.world_from_camera[:3,3]
    result.update(status="predicted_surface_point",optical_z_m=z,
                  predicted_surface_point_world_m=point.tolist(),
                  point_scope="cached model depth at sampled pixel, not object center, insertion axis, grasp/contact TCP or calibrated accuracy",
                  other_camera_predictions={c:projection(point,snapshot.views[c])if c in snapshot.views else dict(status="camera_view_missing")
                                            for c in CAMERAS if c!=camera})
    return result


@dataclass(frozen=True)
class Snapshot:
    metadata_json: str
    views: MappingProxyType
    stamp: tuple
    support: np.ndarray
    confidences: MappingProxyType

    @property
    def metadata(self):
        return json.loads(self.metadata_json)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _array(value):
    array = np.array(value, copy=True)
    array.setflags(write=False)
    return array


class GeometryStore:
    """Current-only CPU snapshot prepared from real worker frame artifacts.

    Preparation follows Memory admission, but is not a Runtime commit. The query
    boundary separately checks the final observation event/error/stamp. Arrays
    are detached from worker files once; no npz/image copying or historical dense
    cache is created. Immutable source definitions and small replies are audited.
    """
    def __init__(self, worker_directory, audit_directory, multiview):
        self.worker_directory = Path(worker_directory)
        self.audit_directory = Path(audit_directory)
        self.multiview = copy.deepcopy(multiview)
        self.current = None
        self.unavailable_reason = "not_observed"
        self.replies = OrderedDict()

    def invalidate(self, reason):
        self.current = None
        self.unavailable_reason = reason
        # Retain at most 32 small idempotency records, never old dense arrays.

    def prepare(self, batch, admitted, expected_capture, stamp):
        self.invalidate("publication_in_progress")
        try:
            return self._prepare(batch, admitted, expected_capture, stamp)
        except Exception as exc:
            self.invalidate("source_validation_failed")
            return {"status": "unavailable", "reason": self.unavailable_reason,
                    "error_type": type(exc).__name__}

    def _prepare(self, batch, admitted, expected_capture, stamp):
        if batch.get("status") != "ok" or admitted.get("status") != "ok":
            self.invalidate("observation_" + str(batch.get("status", "unavailable")))
            return {"status": "unavailable", "reason": self.unavailable_reason}
        if not self.multiview or expected_capture is None:
            self.invalidate("pinned_multiview_cache_unavailable")
            return {"status": "unavailable", "reason": self.unavailable_reason}
        sample = batch["sample_index"]
        if type(sample) is not int or sample < 0 or len(stamp) != 2 or any(type(x) is not int or x < 0 for x in stamp):
            raise ValueError("Exact worker sample and host observation stamp required")
        frame = self.worker_directory / f"frame-{sample:06d}"
        if frame.resolve().parent != self.worker_directory.resolve():
            raise ValueError("Worker frame path escape")
        names = ("capture.json", "multiview.json", "multiview.npz", "calibration.json", "depth.npy")
        paths = {name: frame / name for name in names}
        if any(path.resolve().parent != frame.resolve() or not path.is_file() for path in paths.values()):
            raise ValueError("Immutable frame artifacts missing/escaped")
        if Path(batch["processed_rgb_path"]).resolve() != (frame / "processed_rgb.png").resolve():
            raise ValueError("Admitted reference image does not identify this worker sample")
        capture = json.loads(paths["capture.json"].read_text())
        if capture != expected_capture or capture.get("schema") != "oeh.perception.capture.v1":
            raise ValueError("Capture manifest differs from host-owned same-observation capture")
        if batch["time"] != capture["sim_time_s"] or admitted["context"]["snapshot_time"] != batch["time"]:
            raise ValueError("Memory observation time differs from this capture")
        status = batch.get("multiview_status", {})
        if status.get("capture_id") != capture["capture_id"] or status.get("fresh_geometry") is not True:
            raise ValueError("No fresh metric geometry for this capture")
        provenance = json.loads(paths["multiview.json"].read_text())
        if provenance["capture_id"] != capture["capture_id"] or provenance["capture_digest"] != canonical_sha(capture):
            raise ValueError("Prediction belongs to another capture")
        cameras = self.multiview["cameras"]
        if provenance["cameras"] != cameras or [v["camera"] for v in capture["views"]] != cameras:
            raise ValueError("Prediction camera identities/order differ")
        if provenance["reference"] != self.multiview["reference"] or batch["camera"] != provenance["reference"]:
            raise ValueError("Published reference differs")
        model = provenance["model"]
        for key, length in (("checkpoint_sha256", 64), ("api_sha256", 64), ("config_sha256", 64), ("source_revision", 40)):
            value = self.multiview[key]
            if not isinstance(value, str) or len(value) != length or any(c not in "0123456789abcdef" for c in value) or model[key] != value:
                raise ValueError("Pinned startup model identity missing/mismatched")
        if model["backend"] != self.multiview["backend"]:
            raise ValueError("Model backend differs from trusted worker configuration")
        text(model["model_name"], "model_name")
        missing = [key for key in ("numeric_state", "execution_digest") if key not in provenance]
        if missing:
            self.invalidate("numeric_execution_identity_unreported")
            return {"status": "unavailable", "reason": self.unavailable_reason,
                    "missing_provenance_fields": missing}
        numeric = provenance["numeric_state"]
        if numeric["stable"] is not True or numeric["before"] != numeric["after"]:
            raise ValueError("Numeric conditions changed inside inference")
        sha(provenance["inference_digest"], "inference_digest")
        sha(provenance["execution_digest"], "execution_digest")
        if provenance["execution_digest"] != canonical_sha({"inference_digest": provenance["inference_digest"], "numeric_state_before": numeric["before"]}):
            raise ValueError("Inference execution identity differs")
        calibration = json.loads(paths["calibration.json"].read_text())
        if (calibration["scene_frame_id"] != capture["capture_id"] or calibration["time"] != batch["time"]
                or calibration["units"] != "m" or calibration["convention"] != "opencv"):
            raise ValueError("Reference calibration does not identify this observation")
        arrays, confidences = {}, {}
        reference = provenance["reference"]
        with np.load(paths["multiview.npz"], allow_pickle=False) as wire:
            metadata = json.loads(str(wire["metadata"]))
            if metadata["provenance"] != provenance or [v["camera"] for v in metadata["views"]] != cameras:
                raise ValueError("Worker wire provenance differs from publication")
            support = _array(wire["support"])
            if (not np.issubdtype(support.dtype, np.integer) or (support < 0).any()
                    or (support > len(cameras) - 1).any()):
                raise ValueError("Invalid consistency-support counts")
            for i, (view, raw) in enumerate(zip(metadata["views"], capture["views"])):
                name = view["camera"]
                cal = raw["calibration"]
                if (cal["units"] != "m" or cal["convention"] != "opencv"
                        or cal["distortion"] != {"model": "none", "coefficients": []}):
                    raise ValueError("Unsupported public camera convention")
                sha(raw["rgb_sha256"], "rgb_sha256")
                depth = wire["depth"] if name == reference else wire[f"view_{i}_depth"]
                item = View.create({"camera": name, "original_shape": view["original_shape"], "depth": depth,
                    "K": wire[f"view_{i}_K"], "world_from_camera": wire[f"view_{i}_world_from_camera"],
                    "pixel_from_original": view["pixel_from_original"]})
                if (list(item.original_shape) != list(cal["rgb_shape"][:2])
                        or not np.allclose(item.K, item.pixel_from_original @ np.asarray(cal["K"]), atol=1e-6, rtol=1e-6)
                        or not np.allclose(item.world_from_camera, cal["world_from_camera"], atol=1e-9, rtol=0)):
                    raise ValueError("Pixel affine/K/T do not match original public camera")
                if name == reference:
                    if (not np.array_equal(item.depth, np.load(paths["depth.npy"], allow_pickle=False), equal_nan=True)
                            or not np.array_equal(item.K, calibration["K_processed"])
                            or not np.array_equal(item.world_from_camera, calibration["world_from_camera"])
                            or calibration["original_shape"] != list(item.original_shape)
                            or calibration["camera"] != reference or calibration["frame_id"] != cal["frame_id"]
                            or not np.array_equal(item.pixel_from_original, calibration["pixel_from_original"])
                            or support.shape != item.depth.shape):
                        raise ValueError("Query reference would differ from the admitted published depth")
                confidence = _array(wire[f"view_{i}_raw_confidence"])
                if confidence.shape != item.depth.shape:
                    raise ValueError("Unaligned raw confidence")
                arrays[name], confidences[name] = item, confidence
        # Only these known public fields enter the source definition. Never dump
        # arbitrary provenance/configuration or read private model/native state.
        source = {"protocol": PROTOCOL, "frame_id": capture["capture_id"], "episode_id": capture["episode_id"],
            "measurement_time_s": batch["time"], "native_step": stamp[0], "observation_sequence": stamp[1],
            "capture_sha256": canonical_sha(capture), "artifacts": {name: file_sha(path) for name, path in paths.items()},
            "model": {key: model[key] for key in ("backend", "model_name", "checkpoint_sha256", "config_sha256", "source_revision", "api_sha256")},
            "numeric_profile_sha256": canonical_sha(numeric["before"]), "numeric_state_complete": all(v is not None for v in numeric["before"].values()),
            "inference_digest": provenance["inference_digest"], "execution_digest": provenance["execution_digest"],
            "reference": reference, "coordinate_frame": calibration["frame_id"], "units": "m", "depth_definition": "camera_optical_Z_m",
            "calibration_scope": "same-observation public calibration; renderer agreement not independently verified by this query",
            "views": [{"camera": v["camera"], "rgb_sha256": v["rgb_sha256"],
                **{k: v["calibration"][k] for k in ("calibration_revision", "capture_session", "capture_sequence")},
                "depth_role": "published_reference" if v["camera"] == reference else "raw_unfused_cached_prediction",
                "pixel_from_original": arrays[v["camera"]].pixel_from_original.tolist(),
                "original_shape": list(arrays[v["camera"]].original_shape), "K_processed": arrays[v["camera"]].K.tolist(),
                "world_from_camera": arrays[v["camera"]].world_from_camera.tolist()} for v in capture["views"]]}
        source_id = "geometry-" + canonical_sha(source)[:24]
        source["source_id"] = source_id
        self.audit_directory.mkdir(parents=True, exist_ok=True)
        path = self.audit_directory / (source_id + ".json")
        encoded = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if path.exists() and path.read_text() != encoded:
            raise ValueError("Immutable source identity collision")
        path.write_text(encoded)
        self.current = Snapshot(encoded, MappingProxyType(arrays), tuple(stamp), support, MappingProxyType(confidences))
        self.unavailable_reason = None
        return {"status": "prepared_not_yet_runtime_committed", "source_id": source_id}

    def compute(self, snapshot, value, binding):
        meta = snapshot.metadata
        source = {k: meta[k] for k in ("source_id", "frame_id", "measurement_time_s", "native_step", "coordinate_frame", "units", "depth_definition")}
        source["views"] = [{k: v[k] for k in ("camera", "calibration_revision", "capture_session", "capture_sequence", "original_shape", "depth_role")} for v in meta["views"]]
        source["model_backend"] = meta["model"]["backend"]
        rows = [one_point(snapshot, point) for point in value["points"]]
        for row in rows:
            if row["status"] == "predicted_surface_point":
                u, v = row["sampled_processed_pixel"]
                confidence = snapshot.confidences[row["camera"]][v, u]
                row["raw_model_confidence"] = float(confidence) if np.isfinite(confidence) else None
                row["supporting_views"] = int(snapshot.support[v, u]) if row["camera"] == meta["reference"] else None
                for other in row["other_camera_predictions"].values():
                    residual = other.get("signed_z_difference_m")
                    other["possible_occlusion"] = residual > .02 if residual is not None else None
        return {"protocol": PROTOCOL, "query_id": value["query_id"], "status": "computed",
            "source": source, "task_binding_at_query": copy.deepcopy(binding), "points": rows,
            "model_calls": 0, "native_actions": 0, "memory_fact_writes": 0,
            "accuracy": "uncalibrated; local spread/raw confidence/cross-view residual do not verify semantic correspondence, visibility or accuracy"}


def _failure(value, status, reason):
    return {"protocol": PROTOCOL, "query_id": value["query_id"], "status": status, "reason": reason,
            "points": [], "model_calls": 0, "native_actions": 0, "memory_fact_writes": 0}


def _fresh(runtime, packet, value, snapshot):
    from ..planner import stamp
    ready = getattr(runtime, "planner_observation_ready", None)
    scene = getattr(runtime.stmem, "latest_scene", None) or {}
    return (not getattr(runtime, "closed", False) and not getattr(runtime.gate, "stopped", False)
        and ready is not None and ready.is_set()
        and not getattr(runtime, "planner_observation_error", False)
        and getattr(runtime, "observed_step", None) == runtime.gate.step
        and getattr(runtime, "planner_packet_stamp", None) == stamp(runtime) == snapshot.stamp
        and packet.get("native_step") == runtime.gate.step
        and packet.get("observation_id") == runtime.review.observation_id == value["observation_id"]
        and packet.get("request_id") == value["request_id"]
        and packet.get("sim_time_s") == snapshot.metadata["measurement_time_s"]
        and scene.get("frame_id") == snapshot.metadata["frame_id"]
        and scene.get("sim_time") == snapshot.metadata["measurement_time_s"]
        and packet.get("scene_frame", {}).get("frame_id") == snapshot.metadata["frame_id"] == value["scene_frame_id"])


async def query_geometry(runtime, value, packet, binding):
    validate_request(value)
    if not enabled(runtime.cfg) or runtime.cfg.get("mode") != "planner":
        raise ValueError("query_geometry is disabled")
    if (value["request_id"] != packet.get("request_id") or value["observation_id"] != packet.get("observation_id")
            or runtime.review.closed(packet["request_id"])):
        raise ValueError("query_geometry belongs to another request/observation")
    tree = getattr(runtime, "task_tree", None)
    if tree is not None:
        tree.check_binding(binding)
    elif binding is not None:
        raise ValueError("No task tree accepts this binding")
    store = getattr(getattr(runtime, "stmem", None), "geometry_store", None)
    if store is None:
        return _failure(value, "unavailable", "pinned_cache_not_published")
    key = (value["request_id"], value["query_id"])
    signature = canonical_sha({"action": value, "binding": binding})
    existing = store.replies.get(key)
    if existing and existing[0] != signature:
        raise ValueError("query_geometry query_id reused with different inputs/binding")
    snapshot = store.current
    if snapshot is None:
        return _failure(value, "unavailable", store.unavailable_reason)
    if not _fresh(runtime, packet, value, snapshot):
        return _failure(value, "stale", "observation_not_finally_committed_or_changed")
    if existing:
        if existing[2] != snapshot.metadata["source_id"]:
            return _failure(value, "stale", "source_changed")
        return copy.deepcopy(existing[1])
    response = await asyncio.to_thread(store.compute, snapshot, value, binding)
    if store.current is not snapshot or not _fresh(runtime, packet, value, snapshot):
        return _failure(value, "stale", "observation_changed_during_cpu_query")
    if tree is not None:
        tree.check_binding(binding)
    store.replies[key] = (signature, copy.deepcopy(response), snapshot.metadata["source_id"])
    while len(store.replies) > 32:
        store.replies.popitem(last=False)
    # The normal Context operation journal owns returned replies. This store only
    # keeps bounded idempotency, not a second conversation or Memory history.
    return response


