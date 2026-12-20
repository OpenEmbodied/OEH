"""General locate: geometry on synthetic cameras, the socket service with the fake segmenter, and the import boundary.

Every camera here is made up for the test (poses, focal length, image size); none is a fact of any real scene.
"""
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types

import numpy as np
import pytest

from oeh_policy.contracts import CAMERAS
from oeh_policy.general import locate, locate_geometry as geo, locate_service

# Sockets need a short path (about a hundred bytes at most): the workstation's scratch directory when it is there.
SCRATCH = os.environ.get("OEH_GENERAL_LOCATE_TMP", "/Volumes/PSSD-1T/tmp-deploy/general-trunk/tmp-locate")
H, W, F, RADIUS = 240, 320, 300.0, 6.0  # a synthetic image, focal length (pixels) and marker radius (pixels)
K = [[F, 0.0, (W - 1) / 2], [0.0, F, (H - 1) / 2], [0.0, 0.0, 1.0]]
EYES = dict(zip(CAMERAS, ([1.0, 0.0, 0.9], [0.3, 0.6, 0.5], [0.2, -0.7, 0.6])))  # synthetic camera positions, metres
AIM, POINT = [0.2, 0.0, 0.1], [0.25, 0.05, 0.12]  # where the synthetic cameras look, and the point to find
REPLY_KEYS = {"text", "step", "views", "position", "position_from", "residual_m", "crossing_deg", "reprojection_px",
              "camera_parameters", "note"}
VIEW_KEYS = {"found", "score", "center_px", "box_px", "area_px", "candidates", "ray"}
RECORD_KEYS = {"provider", "text", "step", "cameras", "service_seconds", "error", "position", "found"}


def look_at(eye, target, axes):
    """camera-to-world of a camera at ``eye`` looking at ``target``, world +Z up, written out in the named axes."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    above = np.cross(right, forward)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack({"usd": (right, above, -forward), "opencv": (right, -above, forward)}[axes])
    pose[:3, 3] = eye
    return pose


def pinhole(pose, axes, point):
    """The test's own projection, written from the two conventions' definitions (not the module's code)."""
    local = pose[:3, :3].T @ (np.asarray(point, float) - pose[:3, 3])
    x, y, z = local if axes == "opencv" else (local[0], -local[1], -local[2])
    return F * x / z + K[0][2], F * y / z + K[1][2]


def entry(camera, axes="usd"):
    return {"intrinsic_matrix": np.array(K, np.float32), "extrinsic_matrix": look_at(EYES[camera], AIM, axes)}


def picture(u, v):
    rows, columns = np.mgrid[:H, :W]
    image = np.full((H, W, 3), 20, np.uint8)
    image[(columns - u) ** 2 + (rows - v) ** 2 <= RADIUS ** 2] = 255
    return image


def observation(point=POINT, axes="usd", matrices=True):
    vision = {}
    for camera in CAMERAS:
        view = entry(camera, axes)
        vision[camera] = {"color": picture(*pinhole(view["extrinsic_matrix"], axes, point)), **(view if matrices else {})}
    return {"vision": vision, "state": {"left_ee_pose": np.array([.2, .1, .5, 1, 0, 0, 0], np.float32),
                                        "right_ee_pose": np.array([.2, -.1, .5, 1, 0, 0, 0], np.float32)}}


def frame(obs, step=7):
    return {"observation": obs, "step": step, "attempt": "attempt-under-test"}


def params(text="the bright marker", cameras=None):
    return {"text": text, "cameras": cameras}


@pytest.fixture
def start():
    """Start a service on a fresh short socket path; returns the provider configuration for it."""
    running = []

    def start(segmenter=None, seconds=5.0):
        directory = tempfile.mkdtemp(prefix="g", dir=SCRATCH if os.path.isdir(SCRATCH) else None)
        server = locate_service.Service(os.path.join(directory, "s"), segmenter or locate_service.FakeSegmenter(), seconds)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        running.append((server, thread, directory))
        return {"provider": "general", "socket": os.path.join(directory, "s")}

    yield start
    for server, thread, directory in running:
        server.shutdown()
        server.server_close()
        thread.join(5)
        shutil.rmtree(directory, ignore_errors=True)


# --- geometry ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cameras", [CAMERAS, CAMERAS[:2], CAMERAS[1:]])
def test_project_ray_triangulate_round_trip_is_submillimetre(cameras):
    made = {camera: geo.camera_from_observation(entry(camera)) for camera in cameras}
    rays = []
    for camera in cameras:
        pixel = geo.project(made[camera], POINT)
        assert np.allclose(pixel, pinhole(np.array(made[camera]["world_from_camera"]), "usd", POINT), atol=1e-3)
        assert 0 <= pixel[0] <= W - 1 and 0 <= pixel[1] <= H - 1
        rays.append(geo.pixel_ray(made[camera], *pixel))
    solved = geo.triangulate(rays)
    assert solved["reason"] == "" and np.linalg.norm(np.subtract(solved["position"], POINT)) < 1e-9
    assert max(solved["residuals_m"]) < 1e-9 and min(solved["depths_m"]) > 0
    assert geo.MIN_CROSSING_DEG < solved["crossing_deg"] <= 90
    assert made[cameras[0]]["axes"] == geo.EXTRINSIC_CAMERA_AXES and json.dumps(made[cameras[0]])  # plain lists


def test_the_declared_axes_mean_what_they_say(monkeypatch):
    flat = {"intrinsic_matrix": K, "extrinsic_matrix": np.eye(4).tolist()}  # camera axes = world axes
    for axes, forward, up in (("usd", [0, 0, -1], [0, 1, 0]), ("opencv", [0, 0, 1], [0, -1, 0])):
        monkeypatch.setattr(geo, "EXTRINSIC_CAMERA_AXES", axes)
        camera = geo.camera_from_observation(flat)
        origin, centre = geo.pixel_ray(camera, K[0][2], K[1][2])
        assert np.allclose(origin, 0) and np.allclose(centre, forward)
        assert geo.pixel_ray(camera, K[0][2] + 50, K[1][2])[1][0] > 0  # a pixel to the right looks along +X
        assert geo.pixel_ray(camera, K[0][2], K[1][2] - 50)[1] @ np.array(up, float) > 0  # a pixel above looks up
        assert geo.project(camera, np.array(forward, float) * -1.0) is None  # behind the camera


def test_near_parallel_rays_are_refused():
    slight = np.radians(geo.MIN_CROSSING_DEG / 2)
    rays = [([0, 0, 0], [0, 0, 1]), ([0.01, 0, 0], [-np.sin(slight), 0, np.cos(slight)])]
    solved = geo.triangulate(rays)
    assert solved["position"] is None and "parallel" in solved["reason"]
    assert solved["crossing_deg"] == pytest.approx(geo.MIN_CROSSING_DEG / 2)
    facing = geo.triangulate([([0, 0, 0], [0, 0, 1]), ([0, 0, 2], [0, 0, -1])])  # one line, opposite ways
    assert facing["position"] is None and "parallel" in facing["reason"]
    assert geo.triangulate(rays[:1])["position"] is None and geo.triangulate([])["reason"]


def test_a_point_behind_a_camera_is_refused():
    solved = geo.triangulate([([0, 0, 0], [-0.5, 0, 1]), ([1, 0, 0], [0.5, 0, 1])])  # the lines meet at z = -1
    assert solved["position"] is None and "behind" in solved["reason"]
    assert geo.project(geo.camera_from_observation(entry("cam_head")), [3.0, 0.0, 2.0]) is None


def test_missing_matrices_give_none_and_malformed_ones_raise():
    good = entry("cam_head")
    assert geo.camera_from_observation({"color": None}) is None
    assert geo.camera_from_observation({"intrinsic_matrix": good["intrinsic_matrix"]}) is None
    assert geo.camera_from_observation({"extrinsic_matrix": good["extrinsic_matrix"], "intrinsic_matrix": None}) is None

    def changed(name, edit):
        matrix = np.array(good[name], float)
        edit(matrix)
        return {**good, name: matrix}

    bad = [{**good, "intrinsic_matrix": np.eye(4)}, {**good, "extrinsic_matrix": np.eye(3)},
           {**good, "intrinsic_matrix": "pinhole"},
           changed("intrinsic_matrix", lambda m: m.__setitem__((0, 0), np.nan)),
           changed("intrinsic_matrix", lambda m: m.__setitem__((1, 1), -F)),
           changed("intrinsic_matrix", lambda m: m.__setitem__((2, 2), 2.0)),
           changed("extrinsic_matrix", lambda m: m.__setitem__((3, 0), 0.5)),
           changed("extrinsic_matrix", lambda m: m.__setitem__((slice(0, 3), slice(0, 3)), m[:3, :3] * 1.1)),
           changed("extrinsic_matrix", lambda m: m.__setitem__((slice(0, 3), 0), -m[:3, 0])),  # a mirror image
           changed("extrinsic_matrix", lambda m: m.__setitem__((0, 3), np.inf))]
    for view in bad:
        with pytest.raises(ValueError):
            geo.camera_from_observation(view)
    with pytest.raises(ValueError):
        geo.camera_from_observation(None)


def test_the_convention_constant_is_the_single_switch(monkeypatch):
    views = {camera: entry(camera, "usd") for camera in CAMERAS}
    pixels = {camera: pinhole(views[camera]["extrinsic_matrix"], "usd", POINT) for camera in CAMERAS}

    def solve(views):
        made = {camera: geo.camera_from_observation(views[camera]) for camera in CAMERAS}
        return made, geo.triangulate([geo.pixel_ray(made[camera], *pixels[camera]) for camera in CAMERAS])

    made, right = solve(views)
    assert np.linalg.norm(np.subtract(right["position"], POINT)) < 1e-4
    monkeypatch.setattr(geo, "EXTRINSIC_CAMERA_AXES", "opencv")
    flipped, wrong = solve(views)  # the same matrices and pixels, read under the other declaration
    assert flipped["cam_head"]["axes"] == "opencv"
    assert not np.allclose(geo.pixel_ray(made["cam_head"], *pixels["cam_head"])[1],
                           geo.pixel_ray(flipped["cam_head"], *pixels["cam_head"])[1], atol=1e-3)
    assert wrong["position"] is None or np.linalg.norm(np.subtract(wrong["position"], POINT)) > 0.05
    # and matrices that are written in the other convention are read correctly once the constant says so
    _, again = solve({camera: entry(camera, "opencv") for camera in CAMERAS})
    assert np.linalg.norm(np.subtract(again["position"], POINT)) < 1e-4
    monkeypatch.setattr(geo, "EXTRINSIC_CAMERA_AXES", "sideways")
    with pytest.raises(ValueError):
        geo.camera_from_observation(views["cam_head"])


# --- the service's own parts ---------------------------------------------------------------------------------------------

def rectangle(u0, v0, u1, v1):
    mask = np.zeros((H, W), bool)
    mask[v0:v1 + 1, u0:u1 + 1] = True
    return mask


def test_summaries_keep_the_best_and_drop_low_scores():
    assert locate_service.summarise(rectangle(10, 5, 14, 8), 0.9) == {
        "score": 0.9, "center_px": [12.0, 6.5], "box_px": [10, 5, 14, 8], "area_px": 20}
    scores = [locate_service.MIN_SCORE + 0.01 * index for index in range(locate_service.TOP_K + 2)]

    class Scripted:
        def candidates(self, image, text):
            return ([(rectangle(4 * index, 0, 4 * index + 2, 2), score) for index, score in enumerate(scores)]
                    + [(rectangle(0, 20, 5, 25), locate_service.MIN_SCORE - 0.01), (rectangle(0, 30, 5, 35), float("nan")),
                       (np.zeros((H, W), bool), 1.0)])

    views = locate_service.measure(Scripted(), {"cam_head": np.zeros((H, W, 3), np.uint8)}, "thing")["views"]
    best = sorted(scores, reverse=True)[:locate_service.TOP_K]
    assert [item["score"] for item in views["cam_head"]] == best
    assert all(set(item) == {"score", "center_px", "box_px", "area_px"} for item in views["cam_head"])

    class WrongSize:
        def candidates(self, image, text):
            return [(np.ones((H // 2, W // 2), bool), 1.0)]

    with pytest.raises(ValueError):
        locate_service.measure(WrongSize(), {"cam_head": np.zeros((H, W, 3), np.uint8)}, "thing")


def test_the_fake_segmenter_ignores_the_text():
    fake, image = locate_service.FakeSegmenter(), picture(100.0, 50.0)
    (mask, score), = fake.candidates(image, "a thing")
    assert score == 1.0 and np.array_equal(mask, fake.candidates(image, "something else entirely")[0][0])
    assert locate_service.summarise(mask, score)["center_px"] == [100.0, 50.0]
    assert fake.candidates(np.full((H, W, 3), 20, np.uint8), "a thing") == []


def test_the_sam3_adapter_against_a_stand_in_wrapper(monkeypatch):
    """Only the adapter's own steps, on a stand-in with the documented outputs: the real model is not exercised here."""
    seen = {}

    def tensor(array):  # the few tensor methods the adapter calls
        array = np.asarray(array)
        return types.SimpleNamespace(detach=lambda: tensor(array), float=lambda: tensor(array.astype(np.float32)),
                                     cpu=lambda: tensor(array), numpy=lambda: array)

    def set_text_prompt(prompt, state):
        seen.update(prompt=prompt, state=state)
        masks = np.zeros((2, 1, H, W), bool)
        masks[0, 0, :4, :4], masks[1, 0, 10:20, 10:20] = True, True
        return {"masks": tensor(masks), "scores": tensor([0.4, 0.8])}

    def state_for(pixels):
        seen["pixels"] = pixels.shape, pixels.dtype
        return "state"

    model = types.SimpleNamespace(_processor=types.SimpleNamespace(set_text_prompt=set_text_prompt),
                                  _state_for=state_for, _autocast=contextlib.nullcontext)
    wrapper = types.ModuleType("pyrualean.hosts.sam3_local")
    wrapper.shared = lambda checkpoint, device: seen.update(checkpoint=checkpoint, device=device) or model
    for name in ("pyrualean", "pyrualean.hosts"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "pyrualean.hosts.sam3_local", wrapper)
    segmenter = locate_service.Sam3Segmenter("weights.pt", 0)
    assert seen == {}  # nothing is loaded before the first use
    found = segmenter.candidates(np.zeros((H, W, 3), np.uint8), "a thing")
    assert [round(score, 3) for _, score in found] == [0.8, 0.4]
    assert [(mask.shape, mask.dtype, int(mask.sum())) for mask, _ in found] == [((H, W), bool, 100), ((H, W), bool, 16)]
    assert seen == {"checkpoint": "weights.pt", "device": 0, "prompt": "a thing", "state": "state",
                    "pixels": ((H, W, 3), np.uint8)}


# --- end to end over a Unix socket ------------------------------------------------------------------------------------------

def test_serve_end_to_end_with_camera_matrices(start, monkeypatch):
    sent = []
    send = locate.send
    monkeypatch.setattr(locate, "send", lambda connection, header, payload=b"": (
        sent.append((header, payload)), send(connection, header, payload))[1])
    reply, record = locate.serve(locate.make(start()), params("  the bright marker "), frame(observation()))
    assert set(reply) == REPLY_KEYS and set(reply["views"]) == set(CAMERAS)
    assert all(set(view) == VIEW_KEYS for view in reply["views"].values())
    assert reply["text"] == "the bright marker" and reply["step"] == 7 and reply["note"] == ""
    assert reply["camera_parameters"] == "observation" and reply["position_from"] == list(CAMERAS)
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003
    assert reply["residual_m"] < 0.003 and reply["crossing_deg"] > geo.MIN_CROSSING_DEG
    assert set(reply["reprojection_px"]) == set(CAMERAS) and max(reply["reprojection_px"].values()) < 1.0
    for camera, view in reply["views"].items():
        expected = pinhole(look_at(EYES[camera], AIM, "usd"), "usd", POINT)
        assert view["found"] is True and view["score"] == 1.0 and view["candidates"] == 1
        assert np.allclose(view["center_px"], expected, atol=0.5) and view["area_px"] > RADIUS ** 2
        assert view["box_px"][0] < expected[0] < view["box_px"][2] and view["box_px"][1] < expected[1] < view["box_px"][3]
        assert np.allclose(view["ray"]["origin"], EYES[camera], atol=1e-4)
        assert np.linalg.norm(view["ray"]["direction"]) == pytest.approx(1.0, abs=1e-5)
    assert len(json.dumps(reply, allow_nan=False)) < 4096
    assert set(record) == RECORD_KEYS and json.dumps(record, allow_nan=False)
    assert record["provider"] == "general" and record["error"] is None and record["found"] == list(CAMERAS)
    assert record["position"] == reply["position"] and record["cameras"] == list(CAMERAS) and record["service_seconds"] >= 0
    # only the text and the images crossed the socket
    (header, payload), = sent
    assert header == {"protocol": locate.PROTOCOL, "text": "the bright marker", "cameras": list(CAMERAS)}
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        assert sorted(arrays.files) == sorted(CAMERAS)
        assert all(arrays[camera].shape == (H, W, 3) and arrays[camera].dtype == np.uint8 for camera in CAMERAS)


def test_serve_with_selected_cameras(start):
    spec, obs = start(), observation()
    two, _ = locate.serve(locate.make(spec), params(cameras=["cam_right_wrist", "cam_head"]), frame(obs))
    assert list(two["views"]) == ["cam_head", "cam_right_wrist"] == two["position_from"]
    assert np.linalg.norm(np.subtract(two["position"], POINT)) < 0.003
    one, record = locate.serve(locate.make(spec), params(cameras=["cam_head"]), frame(obs))
    assert one["position"] is None and one["position_from"] == [] and one["reprojection_px"] is None
    assert one["views"]["cam_head"]["ray"] is not None and "two cameras" in one["note"]
    assert record["found"] == ["cam_head"] and record["position"] is None


def test_serve_without_camera_matrices(start):
    reply, record = locate.serve(locate.make(start()), params(), frame(observation(matrices=False)))
    assert set(reply) == REPLY_KEYS and reply["camera_parameters"] == "absent" and "absent" in reply["note"]
    assert reply["position"] is None and reply["position_from"] == [] and reply["residual_m"] is None
    assert reply["crossing_deg"] is None and reply["reprojection_px"] is None
    for camera, view in reply["views"].items():
        assert view["found"] is True and view["ray"] is None
        assert np.allclose(view["center_px"], pinhole(look_at(EYES[camera], AIM, "usd"), "usd", POINT), atol=0.5)
    assert record["error"] is None and record["found"] == list(CAMERAS)


def test_serve_with_one_malformed_matrix_uses_the_other_cameras(start):
    obs = observation()
    obs["vision"]["cam_left_wrist"]["extrinsic_matrix"] = np.eye(3)
    reply, record = locate.serve(locate.make(start()), params(), frame(obs))
    assert reply["position_from"] == ["cam_head", "cam_right_wrist"] and reply["camera_parameters"] == "observation"
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003
    assert reply["views"]["cam_left_wrist"]["found"] is True and reply["views"]["cam_left_wrist"]["ray"] is None
    assert "malformed" in reply["note"] and "cam_left_wrist" in record["error"]


def test_a_refused_triangulation_and_several_matches_are_said_in_the_note():
    near = {"cam_head": [1.0, 0.0, 0.9], "cam_left_wrist": [1.0, 0.01, 0.9]}  # two synthetic cameras a centimetre apart
    made, found = {}, {}
    for camera, eye in near.items():
        pose = look_at(eye, AIM, "usd")
        made[camera] = geo.camera_from_observation({"intrinsic_matrix": K, "extrinsic_matrix": pose})
        found[camera] = [{"score": 0.9, "center_px": list(pinhole(pose, "usd", POINT)), "box_px": [0, 0, 1, 1], "area_px": 4}]
    reply = locate.reading("a thing", 3, list(near), found, made)
    assert set(reply) == REPLY_KEYS and reply["position"] is None and reply["position_from"] == []
    assert 0 < reply["crossing_deg"] < geo.MIN_CROSSING_DEG and "parallel" in reply["note"]
    assert all(view["ray"] is not None for view in reply["views"].values())
    made, found = {camera: geo.camera_from_observation(entry(camera)) for camera in CAMERAS}, {}
    for camera in CAMERAS:
        centre = list(pinhole(look_at(EYES[camera], AIM, "usd"), "usd", POINT))
        found[camera] = [{"score": 0.5, "center_px": [5.0, 5.0], "box_px": [0, 0, 9, 9], "area_px": 100},
                         {"score": 0.9, "center_px": centre, "box_px": [0, 0, 1, 1], "area_px": 4}]
    reply = locate.reading("a thing", 3, list(CAMERAS), found, made)
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 1e-3  # the best-scoring candidate, not the first
    assert all(view["candidates"] == 2 and view["score"] == 0.9 for view in reply["views"].values())
    assert "Several regions" in reply["note"] and len(reply["note"]) <= locate.MAX_NOTE_CHARS


def test_serve_when_nothing_matches(start):
    obs = observation()
    for camera in CAMERAS:
        obs["vision"][camera]["color"] = np.full((H, W, 3), 20, np.uint8)
    reply, record = locate.serve(locate.make(start()), params(), frame(obs))
    assert all(view == {"found": False, "score": None, "center_px": None, "box_px": None, "area_px": None,
                        "candidates": 0, "ray": None} for view in reply["views"].values())
    assert reply["position"] is None and reply["camera_parameters"] == "observation" and "No selected camera" in reply["note"]
    assert record["found"] == [] and record["error"] is None


def test_serve_does_not_raise_when_the_service_is_unreachable():
    directory = tempfile.mkdtemp(prefix="g", dir=SCRATCH if os.path.isdir(SCRATCH) else None)
    try:
        provider = locate.make({"provider": "general", "socket": os.path.join(directory, "none"), "seconds": 1})
        reply, record = locate.serve(provider, params(), frame(observation()))
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    assert set(reply) == REPLY_KEYS and all(set(view) == VIEW_KEYS for view in reply["views"].values())
    assert not any(view["found"] for view in reply["views"].values()) and reply["position"] is None
    assert reply["camera_parameters"] == "observation" and "service" in reply["note"]
    assert record["error"] and record["found"] == [] and record["position"] is None


def test_a_failing_segmenter_fails_that_request_only(start):
    class Flaky(locate_service.FakeSegmenter):
        calls = 0

        def candidates(self, image, text):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("out of memory")
            return super().candidates(image, text)

    provider, obs = locate.make(start(Flaky())), observation()
    failed, record = locate.serve(provider, params(), frame(obs))
    assert failed["position"] is None and not any(view["found"] for view in failed["views"].values())
    assert "out of memory" in failed["note"] and "out of memory" in record["error"]
    again, record = locate.serve(provider, params(), frame(obs))
    assert again["position"] is not None and record["error"] is None


def test_a_slow_service_is_a_failed_measurement_within_the_time_bound(start):
    class Slow(locate_service.FakeSegmenter):
        def candidates(self, image, text):
            time.sleep(0.6)
            return super().candidates(image, text)

    provider = locate.make({**start(Slow()), "seconds": 0.1})
    began = time.monotonic()
    reply, record = locate.serve(provider, params(cameras=["cam_head"]), frame(observation()))
    assert time.monotonic() - began < 0.5
    assert reply["views"]["cam_head"]["found"] is False and "service" in reply["note"] and record["error"]


def test_the_service_refuses_anything_but_text_and_images(start):
    spec = start()

    def ask(header, payload):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(5)
            connection.connect(spec["socket"])
            locate.send(connection, header, payload)
            return locate.receive(connection)[0]

    images = {"cam_head": picture(100.0, 50.0)}
    header = {"protocol": locate.PROTOCOL, "text": "a thing", "cameras": ["cam_head"]}
    assert ask(header, locate.pack(images))["result"]["views"]["cam_head"][0]["center_px"] == [100.0, 50.0]
    buffer = io.BytesIO()
    np.savez(buffer, cam_head=images["cam_head"], state=np.zeros(7))
    good = locate.pack(images)
    for bad, payload in (({**header, "state": [0.0] * 7}, good), ({**header, "protocol": "other"}, good),
                         ({**header, "text": " "}, good), ({**header, "cameras": ["cam_top"]}, good),
                         ({**header, "cameras": ["cam_head", "cam_left_wrist"]}, good),
                         (header, buffer.getvalue()), (header, b"not an archive")):
        answer = ask(bad, payload)
        assert set(answer) == {"protocol", "error"} and answer["error"]
    assert "result" in ask(header, locate.pack(images))  # and the service is still there


# --- what the host refuses ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"text": "", "cameras": None}, {"text": "   ", "cameras": None}, {"text": "x" * 201, "cameras": None},
    {"text": 5, "cameras": None}, {"text": "a thing", "cameras": ["cam_top"]}, {"text": "a thing", "cameras": []},
    {"text": "a thing", "cameras": ["cam_head", "cam_head"]}, {"text": "a thing", "cameras": "cam_head"},
    {"text": "a thing", "cameras": [["cam_head"]]}, {"text": "a thing", "cameras": None, "near": [0, 0, 0]},
    {"text": "a thing"}, {"cameras": None}, ["a thing", None], None])
def test_bad_params_are_refused(bad):
    provider = locate.make({"provider": "general", "socket": "/nowhere/s"})
    with pytest.raises(ValueError):
        locate.serve(provider, bad, frame(observation()))


def test_a_frame_without_an_observation_is_refused():
    provider = locate.make({"provider": "general", "socket": "/nowhere/s"})
    obs = observation()
    for bad in ({"observation": None, "step": 0, "attempt": ""}, {"step": 0, "attempt": ""}, {"observation": obs, "attempt": ""},
                {"observation": {"state": obs["state"]}, "step": 0, "attempt": ""},
                {"observation": {"vision": {"cam_head": obs["vision"]["cam_head"]}}, "step": 0, "attempt": ""},
                {"observation": {"vision": {camera: {"color": np.zeros((H, W), np.uint8)} for camera in CAMERAS}}, "step": 0}):
        with pytest.raises(ValueError):
            locate.serve(provider, params(), bad)


def test_validate_spec():
    assert locate.PROVIDER == "general" and locate.PROTOCOL == "oeh.general-locate.v1"
    spec = {"provider": "general", "socket": "/run/s"}
    assert locate.validate_spec(spec) == {**spec, "seconds": locate.DEFAULT_SECONDS}
    assert locate.validate_spec({**spec, "seconds": 4})["seconds"] == 4.0
    assert locate.make({**spec, "seconds": 2.5}).seconds == 2.5
    for bad in ({"provider": "general"}, {"socket": "/run/s"}, {**spec, "provider": "other"}, {**spec, "socket": ""},
                {**spec, "socket": 5}, {**spec, "seconds": 0}, {**spec, "seconds": True}, {**spec, "seconds": "3"},
                {**spec, "seconds": float("inf")}, {**spec, "top": 3}, "general", None):
        with pytest.raises(ValueError):
            locate.validate_spec(bad)


# --- the import boundary ----------------------------------------------------------------------------------------------------

def test_the_general_locate_loads_no_old_perception_or_rescue_module():
    code = ("import json, sys\n"
            "import oeh_policy.general.locate, oeh_policy.general.locate_geometry, oeh_policy.general.locate_service\n"
            "print(json.dumps(sorted(sys.modules)))\n")
    done = subprocess.run([sys.executable, "-c", code], env=os.environ, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    loaded = json.loads(done.stdout)
    assert {"oeh_policy.general.locate", "oeh_policy.general.locate_geometry", "oeh_policy.general.locate_service"} <= set(loaded)
    banned = [name for name in loaded if name.startswith(("oeh_policy.rescue_", "oeh_policy.perception"))
              or name == "oeh_policy.sim_truth" or name.split(".")[0] in ("torch", "pyrualean")]
    assert banned == []
