"""Metric geometry, capture isolation and worker-to-memory integration without GT inputs."""
import copy
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_policy.perception.multiview import (
    baseline_scale, fuse_reference, load_capture, make_capture, manifest, prepare_views, save_capture, triangulate_pixels)
from oeh_policy.perception.multiview_models import infer_capture, load_result, save_result, validate_multiview


def capture(n=3):
    names = ["cam_head", "cam_left_wrist", "cam_right_wrist"][:n]
    vision, meta = {}, {}
    for i, name in enumerate(names):
        t = np.eye(4)
        t[0, 3] = .02 * i
        vision[name] = {"color": np.full((42, 56, 3), 40 + i, np.uint8)}
        meta[name] = {"K": [[100, 0, 28], [0, 100, 21], [0, 0, 1]],
                      "world_from_camera": t.tolist(), "rgb_shape": [42, 56],
                      "same_observation": True, "frame_id": "env_relative_world", "units": "m",
                      "convention": "opencv", "distortion": {"model": "none", "coefficients": []},
                      "calibration_revision": "fixture-v1", "capture_session": "test", "capture_sequence": 1,
                      "private_reward": 999, "object_poses": [123]}
    return make_capture(vision, meta, names, capture_id="cap1", episode_id="ep1", sim_time_s=.1)


def settings(n=3, **changes):
    return validate_multiview({"backend": "da3_anyview",
        "cameras": [v["camera"] for v in capture(n)["views"]], "checkpoint_sha256": "a" * 64,
        "api_sha256": "b" * 64, "config_sha256": "d" * 64, "source_revision": "c" * 40, **changes}, "cam_head")


def test_capture_wire_hash_and_public_boundary(tmp_path):
    original = capture()
    assert "private_reward" not in json.dumps(manifest(original))
    assert "object_poses" not in json.dumps(manifest(original))
    path = tmp_path / "capture.npz"
    save_capture(path, original)
    assert manifest(load_capture(path)) == manifest(original)
    with np.load(path, allow_pickle=False) as data:
        altered = dict(data)
    altered["rgb_0"][0, 0] = 255
    np.savez(path, **altered)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_capture(path)


@pytest.mark.parametrize("field,value", [("capture_sequence", 2), ("capture_session", "other"),
    ("units", "cm"), ("distortion", None), ("same_observation", False)])
def test_capture_rejects_incompatible_geometry(field, value):
    cap = capture()
    meta = {v["camera"]: v["calibration"] for v in cap["views"]}
    meta["cam_left_wrist"][field] = value
    with pytest.raises(ValueError):
        make_capture({v["camera"]: {"color": v["rgb"]} for v in cap["views"]}, meta,
            list(meta), capture_id="c", episode_id="e", sim_time_s=1.)


def test_pixel_affine_and_public_extrinsics_survive_resize_crop():
    cap = capture(2)
    cap["views"][1]["rgb"] = np.zeros((56, 56, 3), np.uint8)
    views = prepare_views(cap, 42)
    point = np.array([.03, -.04, 1.2])
    for raw, view in zip(cap["views"], views):
        uv = np.asarray(raw["calibration"]["K"]) @ point
        expected = np.asarray(view["pixel_from_original"]) @ (uv / uv[2])
        actual = view["K"] @ point
        assert np.allclose(expected, actual / actual[2])
        assert view["image"].shape == (28, 42, 3)
        assert np.array_equal(view["world_from_camera"], raw["calibration"]["world_from_camera"])


@pytest.mark.parametrize("n", [2, 3])
def test_known_baseline_restores_metric_scale_even_for_collinear_cameras(n):
    known = np.stack([np.linalg.inv(v["world_from_camera"]) for v in prepare_views(capture(n), 56)])
    pred = known.copy()
    pred[:, :3, 3] *= 4
    scale, info = baseline_scale(pred[:, :3], known, min_baseline_m=.01, max_relative_spread=.25)
    assert scale == pytest.approx(.25)
    assert info["redundant_check"] == (n == 3)
    assert np.allclose(np.full((5, 5), 8.) * scale, 2.)
    pred[:, :3, 3] = 0
    with pytest.raises(ValueError, match="degenerate"):
        baseline_scale(pred, known, min_baseline_m=.01, max_relative_spread=.25)


def test_inconsistent_three_camera_scale_rejected():
    ext = np.stack([np.linalg.inv(v["world_from_camera"]) for v in prepare_views(capture(), 56)])
    pred = ext.copy()
    pred[2, 0, 3] *= 5
    with pytest.raises(ValueError, match="inconsistent"):
        baseline_scale(pred, ext, min_baseline_m=.01, max_relative_spread=.25)


def test_only_exact_legacy_scale_rejection_is_recoverable():
    from oeh_policy.perception.errors import MetricScaleUnavailable, raise_inference_error
    with pytest.raises(MetricScaleUnavailable):
        raise_inference_error({'error':'ValueError: inconsistent predicted camera baseline scale'})
    for message in ['ValueError: capture mismatch', 'RuntimeError: CUDA out of memory',
                    'ValueError: inconsistent predicted camera baseline scale extra text']:
        with pytest.raises(RuntimeError):
            raise_inference_error({'error':message})


def test_rejected_geometry_keeps_evidence_and_lifecycle_then_recovers(tmp_path):
    from oeh_policy.perception.errors import MetricScaleUnavailable
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    from oeh_policy.memory.spatial_service import SpatialMemoryService
    from oeh_policy.context.stmem_events import SpatialEvents
    models=FakeModels(); worker=PerceptionWorker({**models.cfg,'labels':['charger']},tmp_path/'worker',models)
    memory=SpatialMemoryService(tmp_path/'memory',{}); events=SpatialEvents()
    cap=capture(); path=tmp_path/'capture.npz';save_capture(path,cap)
    request={'operation':'observe','input':str(path),'time':.1,'scene_frame_id':cap['capture_id'],
             'frame_id':'env_relative_world','camera':'cam_head'}
    first=memory.observe(worker.process(request)); events.notify(first['context'])
    before=copy.deepcopy(memory.memory.entities); assert before
    original=models.infer_capture
    def reject(*args):raise MetricScaleUnavailable({'relative_spread':.4,'max_relative_spread':.25})
    models.infer_capture=reject
    cap['sim_time_s']=.2;cap['capture_id']='rejected';save_capture(path,cap)
    rejected=worker.process({**request,'time':.2,'scene_frame_id':'rejected'})
    result=memory.observe(rejected)
    assert result['status']=='geometry_unavailable' and result['observations']==[]
    assert memory.memory.entities==before
    assert worker.last_measurement_time==.1
    assert not (tmp_path/'worker/frame-000001/depth.npy').exists()
    assert (tmp_path/'worker/frame-000001/cam_right_wrist.png').exists()
    assert (tmp_path/'worker/frame-000001/geometry-unavailable.json').exists()
    notice=events.notify(result['context']); assert notice['perception']['fresh_geometry'] is False
    assert notice['perception']['last_valid_geometry_time']==.1
    assert memory.read_snapshot()['snapshot']['perception']['status']=='geometry_unavailable'
    models.infer_capture=original
    cap['sim_time_s']=.3;cap['capture_id']='recovered';save_capture(path,cap)
    recovered=memory.observe(worker.process({**request,'time':.3,'scene_frame_id':'recovered'}))
    assert recovered['status']=='ok' and worker.last_measurement_time==.3
    assert events.notify(recovered['context'])['perception']['fresh_geometry'] is True


def test_rejection_cannot_smuggle_measurements_into_memory(tmp_path):
    from oeh_policy.memory.spatial_service import SpatialMemoryService
    memory=SpatialMemoryService(tmp_path/'memory',{})
    with pytest.raises(ValueError,match='rejected-geometry'):
        memory.observe({'schema':'oeh.perception.observation_batch.v1','status':'geometry_unavailable',
            'time':1.,'sample_index':0,'observations':[{'box':'untrusted'}],'multiview_status':{}})
    assert memory.memory.sample_index==-1 and not memory.memory.entities


def fusion(views, mode="consistent_only"):
    return fuse_reference(views, 0, abs_tolerance_m=.015, rel_tolerance=.02, min_support=1, mode=mode)


def plane_views(n=2):
    views = prepare_views(capture(n), 56)
    for view in views:
        view["depth"] = np.ones(view["image"].shape[:2])
    return views


def test_same_world_plane_fuses_only_overlapping_pixels():
    views = plane_views()
    depth, support, info = fusion(views)
    assert np.allclose(depth[:, 2:], 1)
    assert np.isnan(depth[:, :2]).all()
    assert (support[:, 2:] == 1).all()
    assert info["accuracy"] == "uncalibrated_consistency_only"
    assert info["supported_fraction"] == pytest.approx(54 / 56)


@pytest.mark.parametrize("other", [.5, 2., np.nan])
def test_occluded_conflicting_or_missing_depth_never_averaged(other):
    views = plane_views()
    views[1]["depth"][:] = other
    output, support, info = fusion(views)
    assert np.isnan(output).all()
    assert support.sum() == 0
    diagnostic, _, _ = fusion(views, mode="diagnostic")
    assert np.all(diagnostic == 1)
    if other == .5:
        assert info["pairs"][0]["occluded_pixels"] > 0
        assert info["conflict_fraction"] == 0
    elif other == 2.:
        assert info["conflict_fraction"] > 0


def test_third_conflicting_camera_vetoes_average():
    views = plane_views(3)
    views[2]["depth"][:] = 2
    output, _, info = fusion(views)
    assert np.isnan(output[:, 4:]).all()
    assert info["conflict_fraction"] > .8


class FakeModels:
    """Pose-conditioned output fixture, deliberately not proof of network accuracy."""
    def __init__(self, n=3):
        self.cfg = {"multiview": settings(n), "max_edge": 56}
        self.torch = SimpleNamespace(inference_mode=nullcontext)
        self.depth_model = SimpleNamespace(model_name="da3-large", scale_diagnostics={"factor": .5}, inference=self.predict)

    def predict(self, images, **kwargs):
        assert kwargs["align_to_input_ext_scale"] is True
        assert kwargs["ref_view_strategy"] == "first"
        assert np.allclose(kwargs["extrinsics"][1, 0, 3], -.02)
        return SimpleNamespace(depth=np.ones((len(images), *images[0].shape[:2])), conf=None,
                               intrinsics=kwargs["intrinsics"], extrinsics=kwargs["extrinsics"][:, :3])

    def segment(self, image, labels):
        mask = np.zeros(image.shape[:2], bool)
        mask[10:25, 10:25] = True
        return [{"label": "charger", "confidence": .95, "mask": mask}]

    def infer_capture(self, cap, labels):
        return infer_capture(self, cap, labels)


@pytest.mark.parametrize("n", [2, 3])
def test_adapter_wire_and_worker_memory_roundtrip(n, tmp_path):
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    from oeh_policy.memory.spatial_service import SpatialMemoryService
    cap = capture(n)
    models = FakeModels(n)
    result = models.infer_capture(cap, ["charger"])
    path = tmp_path / "result.npz"
    result['segmentation_audit'] = {'schema': 'oeh.segmentation.audit.v1', 'labels': []}
    result['detections'][0]['label_candidates'] = [{'label': 'charger', 'confidence': .8}]
    save_result(path, result)
    reloaded = load_result(path)
    assert reloaded['segmentation_audit'] == result['segmentation_audit']
    assert reloaded['detections'][0]['label_candidates'] == result['detections'][0]['label_candidates']
    assert result["provenance"] == reloaded["provenance"]
    assert np.array_equal(reloaded["depth"], result["depth"])
    source = tmp_path / "input.npz"
    save_capture(source, cap)
    worker = PerceptionWorker({**models.cfg, "labels": ["charger"]}, tmp_path / "worker", models)
    request = {"input": str(source), "time": .1, "camera": "cam_head", "frame_id": "env_relative_world",
               "scene_frame_id": "cap1", "sim_time_s": .1}
    batch = worker.process(request)
    json.dumps(batch, allow_nan=False)
    assert batch["observations"][0]["geometry_provenance"]["depth"] == "DA3-anyview-known-baseline"
    pixels = batch['observations'][0]['pixel_geometry']
    assert pixels['status'] == 'mapped' and pixels['image_size'] == [56, 42]
    diagnostic = json.loads((tmp_path / 'worker/frame-000000/detection-audit.json').read_text())
    assert diagnostic['published'] == len(batch['observations'])
    assert 'segmentation' in diagnostic
    calibration = json.loads((tmp_path / 'worker/frame-000000/calibration.json').read_text())
    assert np.allclose(calibration['pixel_from_original'], np.eye(3))

    memory = SpatialMemoryService(tmp_path / "memory", {})
    memory.observe(batch)
    ctx = memory.read_snapshot()["snapshot"]
    assert ctx["perception"]["capture_id"] == "cap1"
    assert ctx["entities"]
    from oeh_policy.context.stmem_events import SpatialEvents
    events = SpatialEvents()
    notification = events.notify(ctx)
    assert notification['perception']['capture_id'] == 'cap1'
    assert notification['entities'][0]['geometry_quality']['accuracy'] == 'uncalibrated'
    assert events.notify(ctx) is None
    tick = copy.deepcopy(ctx)
    tick['perception']['capture_id'] = 'cap2'
    tick['perception']['measurement_time'] = .2
    assert events.notify(tick) is None
    tick['entities'] = []
    tick['perception']['output_fraction'] = 0.
    assert events.notify(tick)['perception']['output_fraction'] == 0.
    assert len(json.dumps(ctx["perception"])) < 500
    assert not any(k in json.dumps(ctx["perception"]) for k in ("raw_confidence", "intrinsics"))
    assert (tmp_path / "worker/frame-000000/multiview.npz").exists()
    assert (tmp_path / "worker/frame-000000/cam_left_wrist.png").exists()
    with pytest.raises(ValueError, match="mismatch"):
        worker.process({**request, "scene_frame_id": "wrong"})


def test_configuration_and_service_identity_include_geometry_policy():
    from oeh_policy.perception.stmem_inference import identity
    from oeh_policy.configuration import StmemConfiguration
    cfg = {"multiview": settings(), "camera": "cam_head", "api_key": "not-for-worker"}
    layer = StmemConfiguration(cfg)
    assert layer.worker_settings() == {"multiview": settings()}
    other = copy.deepcopy(cfg)
    other["multiview"]["fusion"] = "consistent_only"
    assert identity(cfg) != identity(other)
    for change in ({"checkpoint_sha256": "unknown"}, {"cameras": ["cam_head"]},
                   {"reference": "cam_left_wrist"}, {"min_support": 3}, {"abs_tolerance_m": float("nan")}):
        with pytest.raises(ValueError):
            validate_multiview({**settings(), **change}, "cam_head")


def test_shared_service_uses_capture_protocol_and_cleans_inputs(tmp_path, monkeypatch):
    import socketserver
    import tempfile
    import threading
    import time
    from pathlib import Path
    from oeh_policy.perception import stmem_inference, stmem_perception
    directory = tempfile.TemporaryDirectory(prefix="oeh-mv-", dir="/tmp")
    socket_root = Path(directory.name)
    cfg = {"multiview": settings(), "inference_socket": str(socket_root / "infer.sock"), "perception_seconds": 5}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr("sys.argv", ["inference", "--config", str(config)])
    models = FakeModels()
    monkeypatch.setattr(stmem_perception, "DA3SAM3", lambda cfg: models)
    original_init = socketserver.ThreadingUnixStreamServer.__init__
    servers, errors = [], []

    def init(server, *args, **kwargs):
        original_init(server, *args, **kwargs)
        servers.append(server)

    monkeypatch.setattr(socketserver.ThreadingUnixStreamServer, "__init__", init)

    def run():
        try:
            stmem_inference.main()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not servers and not errors and time.monotonic() < deadline:
            time.sleep(.01)
        assert servers and not errors, errors
        remote = stmem_inference.RemoteModels(cfg)
        result = remote.infer_capture(capture(), ["charger"])
        assert result["provenance"]["capture_id"] == "cap1"
        assert not list(socket_root.glob("*.npz"))
        from oeh_policy.perception.errors import MetricScaleUnavailable
        original = models.infer_capture
        def reject(*args): raise MetricScaleUnavailable({'relative_spread':.4})
        models.infer_capture = reject
        with pytest.raises(MetricScaleUnavailable) as error:
            remote.infer_capture(capture(), ['charger'])
        assert error.value.diagnostics['relative_spread']==.4
        assert not list(socket_root.glob('*.npz'))
        models.infer_capture = original
        assert remote.infer_capture(capture(), ['charger'])['provenance']['capture_id']=='cap1'
        with pytest.raises(RuntimeError, match="differs"):
            stmem_inference.RemoteModels({**cfg, "multiview": settings(fusion="consistent_only")})
    finally:
        if servers:
            servers[0].shutdown()
        thread.join(5)
        directory.cleanup()
    assert not thread.is_alive() and not errors


def test_native_calibration_declares_only_verified_pinhole():
    from oeh_eval.camera_calibration import camera_metadata
    camera = SimpleNamespace(get_world_pose=lambda **kw: (np.zeros(3), [1,0,0,0]),
        get_focal_length=lambda: 10., get_horizontal_aperture=lambda: 20.,
        get_vertical_aperture=lambda: 20.)
    with pytest.raises(ValueError, match='CameraParams'):
        camera_metadata(camera, np.zeros(3), [42,56,3])
    public_params = dict(cameraModel='pinhole',metersPerSceneUnit=1.,renderProductResolution=[56,42],
        cameraProjection=[[1,0,0,0],[0,4/3,0,0],[0,0,.0005,-1],[0,0,.005,0]],
        cameraViewTransform=np.eye(4).ravel().tolist())
    meta = camera_metadata(camera, np.zeros(3), [42,56,3],
        renderer_params=public_params,render_product='/actual/tiled/head')
    assert meta['distortion'] == {'model': 'none', 'coefficients': []}
    assert np.allclose(np.asarray(meta['world_from_camera'])[:3,:3], np.diag([1,-1,-1]))


@pytest.mark.parametrize('n', [2, 3])
def test_triangulation_recovers_metric_point_without_learned_depth(n):
    cap = capture(n)
    point = np.array([.01, -.01, .2])
    pixels = {}
    for v in cap['views']:
        t = np.asarray(v['calibration']['world_from_camera'])
        p = np.asarray(v['calibration']['K']) @ (t[:3,:3].T @ (point - t[:3,3]))
        pixels[v['camera']] = (p[:2]/p[2]).tolist()
    result = triangulate_pixels(cap, pixels)
    assert np.allclose(result['point_world'], point, atol=1e-12)
    assert result['max_ray_residual_m'] < 1e-12
    assert not result['correspondence_verified']
    pixels['cam_left_wrist'][1] += 5
    with pytest.raises(ValueError, match='inconsistent'):
        triangulate_pixels(cap, pixels)


def test_triangulation_rejects_parallel_outside_and_behind():
    cap = capture(2)
    with pytest.raises(ValueError, match='parallel'):
        triangulate_pixels(cap, {'cam_head':[28,21], 'cam_left_wrist':[28,21]})
    with pytest.raises(ValueError, match='outside'):
        triangulate_pixels(cap, {'cam_head':[-1,21], 'cam_left_wrist':[20,21]})
    with pytest.raises(ValueError, match='behind'):
        triangulate_pixels(cap, {'cam_head':[28,21], 'cam_left_wrist':[38,21]})


@pytest.mark.asyncio
async def test_runtime_collects_all_current_cameras_and_rejects_reused_native_capture(tmp_path):
    from unittest.mock import AsyncMock
    from oeh_policy.stmem_runtime import SpatialWorkerClient
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    cap = capture()
    calibration_file = tmp_path / 'calibration.json'
    calibration_file.write_text(json.dumps({'cam_head': {'source': 'observation',
        'frame_id': 'env_relative_world', 'convention': 'opencv', 'units': 'm'}}))
    models = FakeModels()
    cfg = {**models.cfg, 'camera': 'cam_head', 'calibration_file': str(calibration_file),
           'labels': ['charger'], 'perception_seconds': 5}
    runtime = SimpleNamespace(cfg={'stmem': cfg}, output=tmp_path / 'episode', emit=lambda *args: None,
        observation={'vision': {v['camera']: {'color': v['rgb']} for v in cap['views']},
                     'instruction': 'Insert the charger.'},
        stmem_camera_metadata={v['camera']: v['calibration'] for v in cap['views']})
    runtime.output.mkdir()
    client = SpatialWorkerClient(runtime)
    worker = PerceptionWorker(cfg, client.directory / 'perception', models)
    calls = []

    async def request(payload, timeout):
        calls.append(load_capture(payload['input']))
        return worker.process(payload)

    client.request = request
    context = await client.observe(.1)
    assert len(calls[0]['views']) == 3
    assert context['perception']['capture_id'] == client.latest_scene['frame_id']
    assert not list(client.directory.glob('input-*.npz'))
    with pytest.raises(ValueError, match='did not advance'):
        await client.observe(.1)
    for meta in runtime.stmem_camera_metadata.values():
        meta['capture_sequence'] = 2
    context = await client.observe(.2)
    assert context['perception']['measurement_time'] == .2
    assert len(calls) == 2
