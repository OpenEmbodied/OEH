"""General locate, policy-process side: a text chosen at run time, answered from the current observation alone.

``api.locate(text, cameras=None)`` reaches ``serve`` on the host. The selected cameras' RGB images and the text go to
the segmentation service (general/locate_service.py, a separate process with the model) over a Unix socket; the
service answers with candidate regions per camera as pixel summaries; the geometry is done here, from the camera
matrices the observation carries (general/locate_geometry.py). Without matrices a reading is pixels only and says so,
unless the configuration says ``cameras: robot``: then a camera without matrices takes the robot's own camera
constants (general/robot_cameras.py), and the reading says that those are not yet verified.
Nothing in this file knows what a text means, which scene it is, or where a camera stands.

Wire: one request per connection; a message is two big-endian uint32 lengths, a JSON header and a binary payload.
A request's header is ``{"protocol", "text", "cameras"}`` and its payload an ``.npz`` of one uint8 HxWx3 array per
camera. Only images and the text cross this boundary: no robot state, no camera matrix, nothing else.
"""
from __future__ import annotations

import io
import json
import math
import operator
import socket
import struct
import time
from collections.abc import Mapping

import numpy as np

from ..contracts import CAMERAS
from . import locate_geometry as geometry
from . import robot_cameras

PROVIDER = "general"
PROTOCOL = "oeh.general-locate.v1"
# Where a camera's parameters may come from, the values of the configuration's "cameras": the observation alone (the
# default), or the robot's camera constants for a camera whose observation entry carries no matrices.
FROM_OBSERVATION, FROM_ROBOT = "observation", "robot"
UNVERIFIED_NOTE = "The camera constants are the robot's and are not yet verified in a calibration scene."

DEFAULT_SECONDS = 30.0  # seconds allowed to each socket operation of one request, and the service's own bound; a control-design choice
MAX_TEXT_CHARS = 200  # longest locate text in characters, after strip; a control-design choice
MAX_HEADER_BYTES = 16 * 1024  # largest JSON header of one message in bytes; a control-design choice
MAX_PAYLOAD_BYTES = 32 * 1024 * 1024  # largest binary payload (the images) of one message in bytes; a control-design choice
MAX_NOTE_CHARS = 300  # longest note or error text kept in a reply, record or answer, in characters; a control-design choice
READ_CHUNK_BYTES = 256 * 1024  # most bytes asked of the socket in one read; a control-design choice
# decimals kept in a reply or record, by kind of number (metres, pixels, score, unit direction, degrees, seconds); a control-design choice
DECIMALS = {"metres": 4, "pixels": 1, "score": 3, "direction": 6, "degrees": 2, "seconds": 3}


def short(text, limit=MAX_NOTE_CHARS):
    """A text cut to ``limit`` characters, MAX_NOTE_CHARS unless said otherwise."""
    return text if len(text) <= limit else text[:limit - 3] + "..."


def send(connection, header, payload=b""):
    """One message: the two lengths, the JSON header, the payload."""
    raw = json.dumps(header, allow_nan=False).encode()
    if len(raw) > MAX_HEADER_BYTES or len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("locate message exceeds its bound")
    connection.sendall(struct.pack(">II", len(raw), len(payload)) + raw)
    if payload:
        connection.sendall(payload)


def _exact(connection, size):
    chunks = []
    while size:
        chunk = connection.recv(min(size, READ_CHUNK_BYTES))
        if not chunk:
            raise ConnectionError("the peer closed the socket")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def receive(connection):
    """One message as (header dict, payload bytes); ValueError when a length exceeds its bound."""
    head, body = struct.unpack(">II", _exact(connection, 8))
    if head > MAX_HEADER_BYTES or body > MAX_PAYLOAD_BYTES:
        raise ValueError("locate message exceeds its bound")
    header = json.loads(_exact(connection, head))
    if not isinstance(header, dict):
        raise ValueError("a locate header is a JSON dictionary")
    return header, _exact(connection, body)


def check_image(camera, image):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or 0 in image.shape:
        raise ValueError(f"invalid RGB image {camera}")
    return image


def check_text(text):
    """A locate text, stripped: 1..MAX_TEXT_CHARS characters."""
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_TEXT_CHARS:
        raise ValueError(f"locate's text is 1..{MAX_TEXT_CHARS} characters")
    return text.strip()


def check_cameras(cameras):
    """Camera names as sent, in the order of CAMERAS: a non-empty list of distinct names."""
    if (not isinstance(cameras, list) or not cameras or not all(isinstance(camera, str) for camera in cameras)
            or len(set(cameras)) != len(cameras) or not set(cameras) <= set(CAMERAS)):
        raise ValueError(f"locate's cameras are a non-empty list of distinct names from {list(CAMERAS)}")
    return [camera for camera in CAMERAS if camera in cameras]


def check_request(header):
    """The service's check of a request header: the protocol, a text and camera names, nothing more. (text, cameras)."""
    if set(header) != {"protocol", "text", "cameras"} or header["protocol"] != PROTOCOL:
        raise ValueError(f"a request is exactly the protocol {PROTOCOL}, a text and cameras")
    return check_text(header["text"]), check_cameras(header["cameras"])


def pack(images):
    """The request payload: an .npz of one uint8 HxWx3 array per camera, under the camera's name. Nothing else goes in."""
    buffer = io.BytesIO()
    np.savez(buffer, **{camera: check_image(camera, image) for camera, image in images.items()})
    return buffer.getvalue()


def unpack(payload, cameras):
    """The images of exactly ``cameras`` from a request payload; ValueError on any other content."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(cameras):
            raise ValueError("the payload does not hold exactly the requested cameras")
        return {camera: check_image(camera, arrays[camera]) for camera in cameras}


def validate_spec(value):
    """The provider's configuration: exactly ``{"provider": "general", "socket": path}`` plus an optional "seconds"
    and an optional "cameras": "observation" (the same as leaving it out) or "robot" (a camera whose observation entry
    carries no matrices takes the robot's camera constants). "cameras" is in the result only when it was given."""
    if (not isinstance(value, Mapping)
            or not {"provider", "socket"} <= set(value) <= {"provider", "socket", "seconds", "cameras"}):
        raise ValueError("the general locate takes exactly provider, socket and optionally seconds and cameras")
    if value["provider"] != PROVIDER:
        raise ValueError(f"the general locate's provider is {PROVIDER!r}")
    if not isinstance(value["socket"], str) or not value["socket"].strip():
        raise ValueError("the general locate's socket is a Unix socket path")
    seconds = value.get("seconds", DEFAULT_SECONDS)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("the general locate's seconds is a positive number")
    spec = {"provider": PROVIDER, "socket": value["socket"], "seconds": float(seconds)}
    if "cameras" in value:
        if not isinstance(value["cameras"], str) or value["cameras"] not in (FROM_OBSERVATION, FROM_ROBOT):
            raise ValueError(f"the general locate's cameras is {FROM_OBSERVATION!r} or {FROM_ROBOT!r}")
        spec["cameras"] = value["cameras"]
    return spec


def validate_params(params):
    """What a program may send: exactly ``{"text": str, "cameras": None | [names]}``. Returns (text, cameras)."""
    if not isinstance(params, Mapping) or set(params) != {"text", "cameras"}:
        raise ValueError("locate takes exactly a text and cameras")
    cameras = params["cameras"]
    return check_text(params["text"]), list(CAMERAS) if cameras is None else check_cameras(cameras)


def _summary(item):
    """One candidate summary of the service's answer, checked: it crossed a process boundary."""
    try:
        score, area = float(item["score"]), int(item["area_px"])
        centre, bounds = [float(value) for value in item["center_px"]], [int(value) for value in item["box_px"]]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("the service's answer is malformed") from exc
    if len(centre) != 2 or len(bounds) != 4 or area < 1 or not all(math.isfinite(value) for value in (score, *centre)):
        raise ValueError("the service's answer is malformed")
    return {"score": score, "center_px": centre, "box_px": bounds, "area_px": area}


class GeneralLocate:
    """The client of one segmentation service: one request per connection, bounded in time."""

    def __init__(self, spec):
        spec = validate_spec(spec)
        self.socket, self.seconds = spec["socket"], spec["seconds"]
        self.camera_source = spec.get("cameras", FROM_OBSERVATION)

    def candidates(self, text, images):
        """``{camera: [summary, ...]}`` for one text and ``{camera: image}``; every failure raises."""
        cameras = list(images)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.seconds)
            connection.connect(self.socket)
            send(connection, {"protocol": PROTOCOL, "text": text, "cameras": cameras}, pack(images))
            answer, _ = receive(connection)
        if answer.get("protocol") != PROTOCOL:
            raise ValueError("the service answered in another protocol")
        if answer.get("error") is not None:
            raise RuntimeError(f"locate service: {answer['error']}")
        views = answer["result"].get("views") if isinstance(answer.get("result"), dict) else None
        if (not isinstance(views, dict) or set(views) != set(cameras)
                or not all(isinstance(found, list) for found in views.values())):
            raise ValueError("the service's answer is malformed")
        return {camera: [_summary(item) for item in views[camera]] for camera in cameras}


def make(spec):
    """The provider of one attempt, from its validated configuration."""
    return GeneralLocate(spec)


def _rounded(value, kind):
    """A number or a list of numbers at the decimals of its kind."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_rounded(item, kind) for item in value]
    return round(float(value), DECIMALS[kind]) + 0.0  # + 0.0: no negative zero in a reply


def reading(text, step, cameras, found, parameters, error=None, malformed=(), robot=()):
    """The reply of one request, from the service's candidates per camera and each camera's parameters (None: absent).

    ``error`` is what kept the service from answering, ``malformed`` the cameras whose matrices were refused, and
    ``robot`` the cameras whose parameters are the robot's constants and not the observation's. ``camera_parameters``
    is "observation" only when every camera that has parameters has them from the observation, "robot" when any has
    the robot's constants, "absent" when none has any; with "robot" and no calibration yet, the note says so.

    Each camera's best-scoring candidate stands for that view. Every view with a candidate and parameters gives a
    world ray through the candidate's centre; two or more rays are triangulated, and the point is projected back
    into each of those views to report how far it lands from the candidate's centre.
    """
    views, rays, centres = {}, {}, {}
    for camera in cameras:
        candidates = found.get(camera, [])
        best = max(candidates, key=lambda item: item["score"], default=None)
        view = {"found": best is not None, "score": None, "center_px": None, "box_px": None, "area_px": None,
                "candidates": len(candidates), "ray": None}
        if best is not None:
            view.update(score=_rounded(best["score"], "score"), center_px=_rounded(best["center_px"], "pixels"),
                        box_px=list(best["box_px"]), area_px=best["area_px"])
            if parameters.get(camera) is not None:
                origin, direction = geometry.pixel_ray(parameters[camera], *best["center_px"])
                rays[camera], centres[camera] = (origin, direction), best["center_px"]
                view["ray"] = {"origin": _rounded(origin, "metres"), "direction": _rounded(direction, "direction")}
        views[camera] = view
    held = [camera for camera in cameras if parameters.get(camera) is not None]
    source = "absent" if not held else FROM_ROBOT if any(camera in robot for camera in held) else FROM_OBSERVATION
    reply = {"text": text, "step": step, "views": views, "position": None, "position_from": [], "residual_m": None,
             "crossing_deg": None, "reprojection_px": None, "camera_parameters": source, "note": ""}
    refusal = ""
    if len(rays) >= 2:
        solved = geometry.triangulate(list(rays.values()))
        refusal = solved["reason"]
        if solved["crossing_deg"] is not None:
            reply["crossing_deg"] = _rounded(solved["crossing_deg"], "degrees")
        if solved["position"] is not None:
            reply.update(position=_rounded(solved["position"], "metres"), position_from=list(rays),
                         residual_m=_rounded(max(solved["residuals_m"]), "metres"), reprojection_px={})
            for camera in rays:
                pixel = geometry.project(parameters[camera], solved["position"])
                if pixel is not None:
                    reply["reprojection_px"][camera] = _rounded(math.dist(pixel, centres[camera]), "pixels")
    note = short(_note(reply, cameras, len(rays), error, ", ".join(malformed), refusal))
    if source == FROM_ROBOT and not robot_cameras.VERIFIED_IN_CALIBRATION_SCENE:  # said last, and never cut off
        note = f"{short(note, MAX_NOTE_CHARS - len(UNVERIFIED_NOTE) - 1)} {UNVERIFIED_NOTE}".strip()
    reply["note"] = note
    return reply


def _note(reply, cameras, rays, error, malformed, refusal):
    """One sentence on what limits this reading, or ""."""
    views = reply["views"]
    if error:
        return f"The segmentation service gave no answer ({error})."
    if reply["position"] is not None:
        if malformed:
            return f"The camera parameters of {malformed} are malformed and were left out."
        several = [camera for camera in reply["position_from"] if views[camera]["candidates"] > 1]
        if several:
            return (f"Several regions matched in {', '.join(several)}; each view's best-scoring one was used, so judge "
                    "residual_m and reprojection_px.")
        return ""
    if not any(views[camera]["found"] for camera in cameras):
        return "No selected camera found a match for the text."
    if refusal:  # two or more rays were there, and the triangulation said no
        return f"No 3D position: {refusal}."
    if malformed:
        return f"The camera parameters of {malformed} are malformed, so those views give pixels only and there is no 3D position."
    if reply["camera_parameters"] == "absent":
        return "Camera parameters are absent from the observation, so there are pixel readings but no 3D position."
    return f"A 3D position needs two cameras that each have a match and camera parameters; {rays} did."


def _robot_camera(camera, image, state):
    """The robot's constants for one camera, or None when they cannot be established (no such camera, no pose of its
    arm in the state). ValueError when the image is not of the size the constants are for, or the pose is malformed."""
    made = robot_cameras.camera(camera, state)
    if made is not None:
        width, height = robot_cameras.image_size(camera)
        if image.shape[:2] != (height, width):
            raise ValueError(f"the image is {image.shape[1]}x{image.shape[0]} and the robot's camera constants are for "
                             f"{width}x{height}")
    return made


def serve(provider, params, frame):
    """One ``api.locate`` request: (reply for the program, record for the host's log).

    ValueError refuses the call: params that are not exactly a text and cameras, or a frame without the observation
    and its images. A service that cannot be reached, errs or answers late is not a refusal: the reply then has no
    view found and the error in its note, because a failed measurement is not a failed episode.

    A camera's parameters are the matrices of its observation entry whenever the entry carries them. Only when it
    carries none and the provider's configuration says ``cameras: robot`` are they the robot's camera constants, from
    the camera's name and the observation's own ``state``.
    """
    text, cameras = validate_params(params)
    observation = frame.get("observation") if isinstance(frame, Mapping) else None
    vision = observation.get("vision") if isinstance(observation, Mapping) else None
    if not isinstance(vision, Mapping):
        raise ValueError("locate has no observation")
    try:
        step = operator.index(frame.get("step"))
    except TypeError as exc:
        raise ValueError("locate's frame has no step") from exc
    use_robot = getattr(provider, "camera_source", FROM_OBSERVATION) == FROM_ROBOT
    images, parameters, malformed, robot = {}, {}, {}, []
    for camera in cameras:
        view = vision.get(camera)
        if not isinstance(view, Mapping) or view.get("color") is None:
            raise ValueError(f"the observation has no image of {camera}")
        images[camera] = check_image(camera, view["color"])
        try:
            parameters[camera] = geometry.camera_from_observation(view)
            if parameters[camera] is None and use_robot:  # matrices in the observation always win
                parameters[camera] = _robot_camera(camera, images[camera], observation.get("state"))
                if parameters[camera] is not None:
                    robot.append(camera)
        except ValueError as exc:  # reported in the note and the record; the pixels of this view still stand
            parameters[camera] = None
            malformed[camera] = str(exc)
    started, found, error = time.monotonic(), {}, None
    try:
        found = provider.candidates(text, images)
    except Exception as exc:  # noqa: BLE001 - a failed measurement is not a failed episode
        error = short(f"{type(exc).__name__}: {exc}")
    seconds = time.monotonic() - started
    reply = reading(text, step, cameras, found, parameters, error, malformed, robot)
    trouble = "; ".join(([error] if error else [])
                        + [f"camera parameters of {camera}: {reason}" for camera, reason in malformed.items()])
    record = {"provider": PROVIDER, "text": text, "step": step, "cameras": list(cameras),
              "service_seconds": _rounded(seconds, "seconds"), "error": short(trouble) or None,
              "position": None if reply["position"] is None else list(reply["position"]),
              "found": [camera for camera in cameras if reply["views"][camera]["found"]]}
    return reply, record
