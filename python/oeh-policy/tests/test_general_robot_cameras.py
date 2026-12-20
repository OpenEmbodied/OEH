"""Robot camera constants: the official formulae, the stated viewing directions, the rigid wrist mount, the general
locate taking the constants only when its configuration says so, and the import boundary.

Every arm pose, point and picture here is made up for the test. Each expectation is recomputed from the module's
named constants by the test's own arithmetic (axis-angle rotations, its own pinhole), not from literals and not by
the module's code.
"""
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest

from oeh_policy.contracts import CAMERAS
from oeh_policy.general import locate, locate_geometry as geo, locate_service, robot_cameras as rc

# Sockets need a short path (about a hundred bytes at most): the workstation's scratch directory when it is there.
SCRATCH = os.environ.get("OEH_GENERAL_LOCATE_TMP", "/Volumes/PSSD-1T/tmp-deploy/general-trunk/tmp-locate")
# Where the official files may be at hand, to compare the constants with them; the comparison is skipped when absent.
SIMULATOR_CLONE = os.environ.get("OEH_OFFICIAL_SIMULATOR_CLONE",
                                 "/Volumes/PSSD-1T/tmp-deploy/general-trunk-research/RoboDojo-public")
ASSET_FILES = os.environ.get("OEH_OFFICIAL_ASSET_FILES", os.pathsep.join(
    f"/Volumes/PSSD-1T/tmp-deploy/general-trunk/tmp-cameras/{name}" for name in ("dl-robot-config", "dl-urdf")))
HEAD, LEFT, RIGHT = CAMERAS
WRISTS = (LEFT, RIGHT)
RADIUS = 6.0  # the marker's radius in a synthetic picture, pixels
POINT = [0.02, -0.06, 0.80]  # the made-up point to find, metres


def turn(axis, degrees):
    """(quaternion [w, x, y, z], matrix) of a turn about an axis, by the axis-angle formulae."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    angle = math.radians(degrees)
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    matrix = np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross
    return np.array([math.cos(angle / 2), *(math.sin(angle / 2) * axis)]), matrix


def hamilton(p, q):
    """The quaternion of doing q first and then p."""
    (a, b, c, d), (e, f, g, h) = p, q
    return np.array([a * e - b * f - c * g - d * h, a * f + b * e + c * h - d * g,
                     a * g - b * h + c * e + d * f, a * h + b * g - c * f + d * e])


def arm_pose(position, about_vertical_deg, pitched_down_deg):
    """A made-up reported pose [x, y, z, qw, qx, qy, qz]: the link turned about the vertical, then pitched about its own Y."""
    return np.array([*position, *hamilton(turn([0, 0, 1], about_vertical_deg)[0], turn([0, 1, 0], pitched_down_deg)[0])],
                    np.float32)


# two made-up arm poses from which both wrist cameras see POINT
STATE = {"left_ee_pose": arm_pose([-0.22, -0.30, 1.02], 50.0, 25.0), "right_ee_pose": arm_pose([0.25, -0.32, 1.00], 125.0, 20.0)}


def pinhole(camera, point):
    """The test's own projection for a camera in USD axes (+X right, +Y up, looking along -Z): (u, v)."""
    assert camera["axes"] == "usd"
    K, pose = np.array(camera["K"]), np.array(camera["world_from_camera"])
    x, y, z = pose[:3, :3].T @ (np.asarray(point, float) - pose[:3, 3])
    assert z < 0, "the point is behind the camera"
    return K[0, 0] * x / -z + K[0, 2], K[1, 1] * -y / -z + K[1, 2]


def picture(camera, point, size=None):
    """A dark picture of the camera's official size (or ``size``) with a bright disc where the camera sees ``point``."""
    width, height = size or rc.image_size(camera)
    image = np.full((height, width, 3), 20, np.uint8)
    if point is not None:
        u, v = point
        assert RADIUS < u < width - RADIUS and RADIUS < v < height - RADIUS, "the made-up point must be inside the picture"
        rows, columns = np.mgrid[:height, :width]
        image[(columns - u) ** 2 + (rows - v) ** 2 <= RADIUS ** 2] = 255
    return image


def observation(state=STATE, point=POINT):
    """An observation as the official evaluation gives it: three pictures and the state, no camera matrix."""
    vision = {camera: {"color": picture(camera, pinhole(rc.camera(camera, STATE), point))} for camera in CAMERAS}
    return {"vision": vision, **({} if state is None else {"state": state})}


def frame(obs, step=4):
    return {"observation": obs, "step": step, "attempt": "attempt-under-test"}


def params(cameras=None):
    return {"text": "the bright marker", "cameras": cameras}


@pytest.fixture
def start():
    """Start a fake segmentation service on a fresh short socket path; returns the provider configuration for it."""
    running = []

    def start(**more):
        directory = tempfile.mkdtemp(prefix="g", dir=SCRATCH if os.path.isdir(SCRATCH) else None)
        server = locate_service.Service(os.path.join(directory, "s"), locate_service.FakeSegmenter(), 5.0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        running.append((server, thread, directory))
        return {"provider": "general", "socket": os.path.join(directory, "s"), **more}

    yield start
    for server, thread, directory in running:
        server.shutdown()
        server.server_close()
        thread.join(5)
        shutil.rmtree(directory, ignore_errors=True)


# --- intrinsics ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("camera, size, focal_length, horizontal_aperture", [
    (HEAD, rc.HEAD_IMAGE_SIZE_PX, rc.HEAD_FOCAL_LENGTH, rc.HEAD_HORIZONTAL_APERTURE),
    (LEFT, rc.WRIST_IMAGE_SIZE_PX, rc.WRIST_FOCAL_LENGTH, rc.WRIST_HORIZONTAL_APERTURE),
    (RIGHT, rc.WRIST_IMAGE_SIZE_PX, rc.WRIST_FOCAL_LENGTH, rc.WRIST_HORIZONTAL_APERTURE)])
def test_K_is_the_official_formula(camera, size, focal_length, horizontal_aperture):
    width, height = size
    fx = width * focal_length / horizontal_aperture  # the official formula: one focal length in pixels, centre at half the size
    made = rc.camera(camera, STATE)
    assert np.allclose(made["K"], [[fx, 0.0, width / 2], [0.0, fx, height / 2], [0.0, 0.0, 1.0]], rtol=0, atol=1e-9)
    assert rc.image_size(camera) == size and width > height > 0 and fx > 0
    # what the formula means: the rays through the left and right edges span the lens's horizontal field of view
    left, right = (geo.pixel_ray(made, u, height / 2)[1] for u in (0.0, float(width)))
    assert math.degrees(math.acos(left @ right)) == pytest.approx(
        math.degrees(2 * math.atan(horizontal_aperture / (2 * focal_length))), abs=1e-6)
    assert json.dumps(made) and set(made) == {"K", "world_from_camera", "axes"}  # plain lists, the geometry's format
    assert made == rc.camera(camera, STATE)  # the same answer every time: constants


def test_the_two_camera_types_differ_and_the_wrists_share_one():
    assert rc.camera(LEFT, STATE)["K"] == rc.camera(RIGHT, STATE)["K"] != rc.camera(HEAD, STATE)["K"]
    assert rc.image_size("cam_elsewhere") is None and rc.camera("cam_elsewhere", STATE) is None
    assert rc.intrinsics("cam_elsewhere") is None and np.array_equal(rc.intrinsics(HEAD), rc.camera(HEAD, None)["K"])


def test_the_open_question_about_the_vertical_aperture_states_the_two_numbers():
    """The official formula uses one focal length for both axes; the other reading would change the head camera only."""
    question = rc.OPEN_QUESTIONS[0]
    official = rc.intrinsics(HEAD)[1, 1]
    other = rc.HEAD_IMAGE_SIZE_PX[1] * rc.HEAD_FOCAL_LENGTH / rc.HEAD_VERTICAL_APERTURE
    assert f"{official:.2f}" in question and f"{other:.2f}" in question and abs(other - official) > 40
    wrist_other = rc.WRIST_IMAGE_SIZE_PX[1] * rc.WRIST_FOCAL_LENGTH / rc.WRIST_VERTICAL_APERTURE
    assert wrist_other == pytest.approx(rc.intrinsics(LEFT)[1, 1], abs=1e-9)


# --- the head camera -------------------------------------------------------------------------------------------------------

def test_the_head_camera_looks_forward_and_down_at_the_official_tilt():
    head = rc.camera(HEAD, None)  # fixed: it needs no state
    width, height = rc.HEAD_IMAGE_SIZE_PX
    centre = (width / 2, height / 2)
    tilt, second, third = rc.HEAD_EULER_DEG
    assert second == 0 and third == 0  # one angle: the order of the Euler angles cannot change this pose
    # the stated convention: the camera looks along its own -Z, and its frame is the world's turned by ``tilt`` about X
    view = turn([1, 0, 0], tilt)[1] @ [0.0, 0.0, -1.0]
    origin, direction = geo.pixel_ray(head, *centre)
    assert head["axes"] == "usd" and np.allclose(origin, rc.HEAD_POSITION_M) and np.allclose(direction, view)
    assert np.allclose(np.array(head["world_from_camera"])[:3, :3], turn([1, 0, 0], tilt)[1])
    assert math.degrees(math.acos(direction @ [0.0, 0.0, -1.0])) == pytest.approx(tilt)  # the angle to the vertical
    assert direction[2] < 0 < direction[1] and direction[0] == 0  # down and towards +Y, not sideways
    ahead = np.array(rc.HEAD_POSITION_M) + 0.4 * view  # a little in front of and below the camera, on its view line
    assert ahead[2] < rc.HEAD_POSITION_M[2] and ahead[1] > rc.HEAD_POSITION_M[1]
    assert np.allclose(geo.project(head, ahead), centre) and np.allclose(pinhole(head, ahead), centre)
    # which way the picture is up: on a level plane, farther from the camera is higher in the picture and +X is right
    u, v = geo.project(head, ahead)
    farther, sideways = geo.project(head, ahead + [0.0, 0.1, 0.0]), geo.project(head, ahead + [0.1, 0.0, 0.0])
    assert farther[1] < v and farther[0] == pytest.approx(u)
    assert sideways[0] > u and sideways[1] == pytest.approx(v)
    assert geo.project(head, np.array(rc.HEAD_POSITION_M) - 0.4 * view) is None  # behind it


# --- the wrist cameras -------------------------------------------------------------------------------------------------------

def identity_state():
    return {"left_ee_pose": [0, 0, 0, 1, 0, 0, 0], "right_ee_pose": [0, 0, 0, 1, 0, 0, 0]}


@pytest.mark.parametrize("camera", WRISTS)
def test_the_wrist_mount_is_the_chain_the_official_numbers_give(camera):
    """Recomputed here from the named constants: two fixed joints of the description file, then the camera's own
    position and angles in the mount link; rotations by the axis-angle formulae."""
    (roll_a, pitch_a, yaw_a), (roll_b, pitch_b, yaw_b) = rc.EE_TO_CAMERA_BASE_RPY_RAD, rc.CAMERA_BASE_TO_MOUNT_RPY_RAD
    first, about_y, about_z = rc.WRIST_MOUNT_EULER_DEG
    assert roll_a == 0 and pitch_a == 0 and roll_b == 0 and first == 0  # the turns below are all there is
    base = turn([0, 0, 1], math.degrees(yaw_a))[1]  # link -> camera base: a turn about Z only
    # fixed axes: the yaw is applied after the pitch
    mount = base @ turn([0, 0, 1], math.degrees(yaw_b))[1] @ turn([0, 1, 0], math.degrees(pitch_b))[1]
    own = turn([0, 1, 0], about_y)[1] @ turn([0, 0, 1], about_z)[1]  # the official order: about Y, then about the new Z
    position = np.array(rc.EE_TO_CAMERA_BASE_XYZ_M) + base @ rc.CAMERA_BASE_TO_MOUNT_XYZ_M + mount @ rc.WRIST_MOUNT_POSITION_M
    made = rc.camera(camera, identity_state())  # the link's frame is the world's: the pose is the mount itself
    pose = np.array(made["world_from_camera"])
    assert made["axes"] == "usd" and np.allclose(pose[:3, 3], position, atol=1e-12)
    assert np.allclose(pose[:3, :3], mount @ own, atol=1e-12) and np.allclose(pose, rc.ee_from_wrist_camera(), atol=1e-12)
    # in words, as the module's note of what is unconfirmed says them: ahead of and above the link's origin, looking
    # along the link's +X and below it, by the mount's pitch plus what the camera's own angle leaves to a right angle
    width, height = rc.WRIST_IMAGE_SIZE_PX
    view = geo.pixel_ray(made, width / 2, height / 2)[1]
    below = math.degrees(math.atan2(-view[2], view[0]))
    assert below == pytest.approx(math.degrees(pitch_b) + 90.0 - abs(about_y), abs=1e-3)
    assert below == pytest.approx(30.0, abs=0.01)
    assert abs(view[1]) < 1e-4 and np.allclose(position, [0.085, 0.0, 0.051], atol=5e-4)
    assert 90.0 - abs(about_y) == pytest.approx(10.0)  # the other reading named in that note
    target = position + 0.3 * view
    assert np.allclose(geo.project(made, target), (width / 2, height / 2))
    assert geo.project(made, target + [0.0, -0.02, 0.0])[0] > width / 2  # the picture's right is the link's -Y
    assert geo.project(made, target + [0.0, 0.0, 0.02])[1] < height / 2  # the picture's up is the link's +Z side


@pytest.mark.parametrize("camera", WRISTS)
def test_a_wrist_camera_moves_rigidly_with_its_arms_reported_pose(camera):
    name = rc.WRIST_STATE_KEYS[camera]
    at_rest = np.array(rc.camera(camera, STATE)["world_from_camera"])
    reported = np.asarray(STATE[name], float)
    for axis, degrees, shift in (([0, 0, 1], 35.0, [0.1, -0.2, 0.05]), ([1, 2, -1], -110.0, [-0.3, 0.0, 0.2]),
                                 ([0, 1, 0], 180.0, [0.0, 0.0, 0.0]), ([1, 0, 0], 0.0, [0.05, 0.05, 0.05])):
        quaternion, matrix = turn(axis, degrees)
        motion = np.eye(4)
        motion[:3, :3], motion[:3, 3] = matrix, shift
        moved = [*(matrix @ reported[:3] + shift), *hamilton(quaternion, reported[3:])]
        there = np.array(rc.camera(camera, {**STATE, name: moved})["world_from_camera"])
        assert np.allclose(there, motion @ at_rest, atol=1e-6)  # the camera went where the link went
        assert np.allclose(there[:3, :3].T @ there[:3, :3], np.eye(3), atol=1e-9) and np.linalg.det(there[:3, :3]) > 0
    # the same pose with the quaternion's sign flipped is the same pose
    flipped = [*reported[:3], *(-reported[3:])]
    assert np.allclose(rc.camera(camera, {**STATE, name: flipped})["world_from_camera"], at_rest, atol=1e-9)


def test_each_wrist_camera_follows_its_own_arm_and_both_share_the_mount():
    left, right = (np.array(rc.camera(camera, STATE)["world_from_camera"]) for camera in WRISTS)
    assert not np.allclose(left, right)
    reach = np.linalg.norm(rc.ee_from_wrist_camera()[:3, 3])  # how far the camera sits from the link it is fixed to
    assert np.linalg.norm(left[:3, 3] - STATE["left_ee_pose"][:3]) == pytest.approx(reach, abs=1e-6)
    assert np.linalg.norm(right[:3, 3] - STATE["right_ee_pose"][:3]) == pytest.approx(reach, abs=1e-6)
    assert np.linalg.norm(left[:3, 3] - STATE["right_ee_pose"][:3]) > 2 * reach  # and not on the other arm
    swapped = {"left_ee_pose": STATE["right_ee_pose"], "right_ee_pose": STATE["left_ee_pose"]}
    assert np.allclose(rc.camera(LEFT, swapped)["world_from_camera"], right)
    assert np.allclose(rc.camera(RIGHT, swapped)["world_from_camera"], left)
    assert rc.camera(HEAD, STATE) == rc.camera(HEAD, swapped) == rc.camera(HEAD, {})  # the head camera does not move


def test_a_wrist_camera_without_its_arms_pose_is_none_and_a_malformed_pose_raises():
    assert rc.camera(LEFT, {}) is None and rc.camera(LEFT, None) is None and rc.camera(RIGHT, "state") is None
    assert rc.camera(LEFT, {"right_ee_pose": STATE["right_ee_pose"]}) is None
    assert rc.camera(RIGHT, {"right_ee_pose": STATE["right_ee_pose"]}) is not None
    assert rc.camera(LEFT, {"left_ee_pose": None}) is None
    good = [float(value) for value in STATE["left_ee_pose"]]
    for bad in (good[:6], good + [0.0], [good], "pose", good[:3] + [0.0, 0.0, 0.0, 0.0], good[:3] + [1.1, 0.0, 0.0, 0.0],
                good[:6] + [float("nan")], [float("inf")] + good[1:], good[:3] + [1, "x", 0, 0]):
        with pytest.raises(ValueError):
            rc.camera(LEFT, {"left_ee_pose": bad})


def test_the_rotation_rules_are_the_libraries_the_official_code_calls():
    """The official conversion is scipy's intrinsic "XYZ" order in degrees; the description file's angles are fixed-axis."""
    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    for angles in (rc.HEAD_EULER_DEG, rc.WRIST_MOUNT_EULER_DEG, (12.0, -33.0, 71.0), (-170.0, 88.0, 5.0)):
        official = rotation.from_euler("XYZ", angles, degrees=True)  # utils/rotations.py with extrinsic=False, degrees=True
        assert np.allclose(rc.rotation_from_official_euler(angles), official.as_matrix(), atol=1e-12)
        x, y, z, w = official.as_quat()  # the official code hands the quaternion on scalar first
        assert np.allclose(rc.pose_from_state([0.0, 0.0, 0.0, w, x, y, z])[:3, :3], official.as_matrix(), atol=1e-12)
    for angles in (rc.EE_TO_CAMERA_BASE_RPY_RAD, rc.CAMERA_BASE_TO_MOUNT_RPY_RAD, (0.3, -0.2, 1.1)):
        assert np.allclose(rc.rotation_from_urdf_rpy(angles), rotation.from_euler("xyz", angles).as_matrix(), atol=1e-12)
    # with two angles the order matters: the other reading of the wrist's angles is another camera
    other = rotation.from_euler("xyz", rc.WRIST_MOUNT_EULER_DEG, degrees=True).as_matrix()
    assert not np.allclose(other, rc.rotation_from_official_euler(rc.WRIST_MOUNT_EULER_DEG), atol=0.1)


# --- provenance ------------------------------------------------------------------------------------------------------------

def test_describe_states_the_sources_and_what_is_not_confirmed():
    said = rc.describe()
    assert json.loads(json.dumps(said, allow_nan=False)) == said  # plain values for a log
    assert rc.VERIFIED_IN_CALIBRATION_SCENE is False and said["verified_in_calibration_scene"] is False
    assert set(said["cameras"]) == set(CAMERAS) and all(entry["available"] for entry in said["cameras"].values())
    assert {name: entry["convention_confirmed"] for name, entry in said["cameras"].items()} == {
        HEAD: True, LEFT: False, RIGHT: False}
    for name, entry in said["cameras"].items():
        assert bool(entry["unconfirmed"]) is not entry["convention_confirmed"]  # an unconfirmed camera says what is open
        assert entry["axes"] == "usd" and entry["image_size_px"] == list(rc.image_size(name))
        assert entry["needs_state"] == rc.WRIST_STATE_KEYS.get(name) and entry["K"] == rc.camera(name, STATE)["K"]
    assert said["cameras"][HEAD]["world_from_camera"] == rc.camera(HEAD, None)["world_from_camera"]
    assert said["cameras"][LEFT]["ee_from_camera"] == said["cameras"][RIGHT]["ee_from_camera"] == rc.ee_from_wrist_camera().tolist()
    assert said["sources"] == rc.SOURCES and said["open_questions"]
    revisions = {rc.SIMULATOR_REPOSITORY: rc.SIMULATOR_COMMIT, rc.ASSET_REPOSITORY: rc.ASSET_REVISION}
    for source in rc.SOURCES.values():
        assert set(source) == {"repository", "revision", "path", "sha256", "used_for"}
        assert source["revision"] == revisions[source["repository"]] and len(source["revision"]) == 40
        assert len(source["sha256"]) == 64 and set(source["sha256"]) <= set("0123456789abcdef")
        if source["path"].startswith("task/"):  # a file about single tasks may be looked at, never be a source of a value
            assert source["used_for"].startswith("check only, no value taken")
    assert len({source["path"] for source in rc.SOURCES.values()}) == len(rc.SOURCES)


def _digest(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def test_the_constants_equal_the_official_simulator_files_when_a_clone_is_at_hand():
    if not os.path.isdir(os.path.join(SIMULATOR_CLONE, "env_cfg")):
        pytest.skip("no clone of the official simulator repository here")
    yaml = pytest.importorskip("yaml")
    for source in rc.SOURCES.values():
        if source["repository"] == rc.SIMULATOR_REPOSITORY:
            assert _digest(os.path.join(SIMULATOR_CLONE, source["path"])) == source["sha256"], source["path"]
    with open(os.path.join(SIMULATOR_CLONE, rc.SOURCES["camera_config"]["path"]), encoding="utf-8") as handle:
        head = yaml.safe_load(handle)[rc.HEAD_CAMERA]["camera"]
    assert head["type"] == rc.HEAD_CAMERA_TYPE and head["mesh"] == "pinhole"
    assert tuple(head["pos"]) == rc.HEAD_POSITION_M and tuple(head["ori"]) == rc.HEAD_EULER_DEG
    with open(os.path.join(SIMULATOR_CLONE, rc.SOURCES["camera_template"]["path"]), encoding="utf-8") as handle:
        types = {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(handle.read()).body}
    head_type = (rc.HEAD_IMAGE_SIZE_PX, rc.HEAD_FOCAL_LENGTH, rc.HEAD_HORIZONTAL_APERTURE, rc.HEAD_VERTICAL_APERTURE)
    wrist_type = (rc.WRIST_IMAGE_SIZE_PX, rc.WRIST_FOCAL_LENGTH, rc.WRIST_HORIZONTAL_APERTURE, rc.WRIST_VERTICAL_APERTURE)
    for kind, constants in ((types["GEMINI_345LG"], head_type), (types["D435"], wrist_type)):
        assert (kind["resolution"], kind["focal_length"], kind["horizontal_aperture"], kind["vertical_aperture"]) == constants
    assert types["PINHOLE"] == {"position": (0.0, 0.0, 0.0), "orientation": (1.0, 0.0, 0.0, 0.0)}  # the camera sits at its Xform


def test_the_constants_equal_the_official_asset_files_when_they_are_at_hand():
    found = {}
    for directory in ASSET_FILES.split(os.pathsep):
        for name in ("robot_config", "robot_urdf"):
            path = os.path.join(directory, os.path.basename(rc.SOURCES[name]["path"]))
            if os.path.isfile(path):
                found[name] = path
    if set(found) != {"robot_config", "robot_urdf"}:
        pytest.skip("the two official robot asset files are not here")
    yaml = pytest.importorskip("yaml")
    assert all(_digest(path) == rc.SOURCES[name]["sha256"] for name, path in found.items())
    with open(found["robot_config"], encoding="utf-8") as handle:
        robot = yaml.safe_load(handle)
    (mount,) = robot["camera"]  # one camera of the robot, the same file for both arms
    assert robot["ee_link"] == rc.EE_LINK and mount["link"] == rc.WRIST_MOUNT_LINK and mount["type"] == rc.WRIST_CAMERA_TYPE
    assert mount["name"] == "cam_wrist" and mount["mesh"] == "pinhole"
    assert tuple(mount["pos"]) == rc.WRIST_MOUNT_POSITION_M and tuple(mount["ori"]) == rc.WRIST_MOUNT_EULER_DEG
    described = ElementTree.parse(found["robot_urdf"]).getroot()
    joints = {joint.find("child").get("link"): joint for joint in described.findall("joint")}
    chain, link = [], rc.WRIST_MOUNT_LINK
    while link != rc.EE_LINK:  # from the mount link up to the reported link: every joint on the way must be fixed
        joint = joints[link]
        assert joint.get("type") == "fixed"
        origin = joint.find("origin")
        chain.append(tuple(tuple(float(value) for value in origin.get(name).split()) for name in ("xyz", "rpy")))
        link = joint.find("parent").get("link")
    assert chain == [(rc.CAMERA_BASE_TO_MOUNT_XYZ_M, rc.CAMERA_BASE_TO_MOUNT_RPY_RAD),
                     (rc.EE_TO_CAMERA_BASE_XYZ_M, rc.EE_TO_CAMERA_BASE_RPY_RAD)]


# --- the general locate with the robot's constants ------------------------------------------------------------------------------

def test_serve_with_the_robots_constants_and_no_matrices_in_the_observation(start):
    spec, obs = start(), observation()
    assert not any({"intrinsic_matrix", "extrinsic_matrix"} & set(view) for view in obs["vision"].values())
    reply, record = locate.serve(locate.make({**spec, "cameras": "robot"}), params(), frame(obs))
    assert reply["camera_parameters"] == "robot" and reply["position_from"] == list(CAMERAS)
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003
    assert reply["residual_m"] < 0.003 and max(reply["reprojection_px"].values()) < 1.0
    assert reply["note"] == locate.UNVERIFIED_NOTE and "not yet verified" in reply["note"]
    for camera, view in reply["views"].items():
        made = rc.camera(camera, STATE)
        assert view["found"] is True and np.allclose(view["center_px"], pinhole(made, POINT), atol=0.5)
        assert np.allclose(view["ray"]["origin"], np.array(made["world_from_camera"])[:3, 3], atol=1e-4)
    assert record["position"] == reply["position"] and record["error"] is None and json.dumps(reply, allow_nan=False)
    # the same observation without the configuration's word, or with "observation": pixels only, as before
    for same in (spec, {**spec, "cameras": "observation"}):
        plain, record = locate.serve(locate.make(same), params(), frame(obs))
        assert plain["camera_parameters"] == "absent" and plain["position"] is None and "absent" in plain["note"]
        assert "verified" not in plain["note"] and all(view["ray"] is None for view in plain["views"].values())
        assert {camera: view["center_px"] for camera, view in plain["views"].items()} == {
            camera: view["center_px"] for camera, view in reply["views"].items()}
        assert set(plain) == set(reply) and record["position"] is None


@pytest.mark.parametrize("pair", [[HEAD, LEFT], [HEAD, RIGHT], [LEFT, RIGHT]])
def test_serve_with_two_of_the_robots_cameras(start, pair):
    reply, _ = locate.serve(locate.make(start(cameras="robot")), params(pair), frame(observation()))
    assert reply["position_from"] == pair and reply["camera_parameters"] == "robot"
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003 and "not yet verified" in reply["note"]


def test_matrices_in_the_observation_win_over_the_constants(start):
    """A made-up set of other cameras in the observation: the reading must follow them, not the constants."""
    provider, obs, elsewhere = locate.make(start(cameras="robot")), observation(), {}
    for camera, shift in zip(CAMERAS, ([0.05, 0.0, 0.1], [0.0, 0.04, 0.03], [-0.03, 0.0, 0.05])):
        made = rc.camera(camera, STATE)
        pose = np.array(made["world_from_camera"])
        pose[:3, 3] += shift  # another camera position than the constant one
        elsewhere[camera] = {**made, "world_from_camera": pose.tolist()}
        obs["vision"][camera] = {"color": picture(camera, pinhole(elsewhere[camera], POINT)),
                                 "intrinsic_matrix": np.array(made["K"]), "extrinsic_matrix": pose}
    reply, _ = locate.serve(provider, params(), frame(obs))
    assert reply["camera_parameters"] == "observation" and reply["note"] == ""
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003
    assert np.allclose(reply["views"][HEAD]["ray"]["origin"], np.array(elsewhere[HEAD]["world_from_camera"])[:3, 3], atol=1e-4)
    # mixed: the wrists' entries lose their matrices and take the constants; the head keeps the observation's
    for camera in WRISTS:
        obs["vision"][camera] = {"color": picture(camera, pinhole(rc.camera(camera, STATE), POINT))}
    mixed, _ = locate.serve(provider, params(), frame(obs))
    assert mixed["camera_parameters"] == "robot" and mixed["note"] == locate.UNVERIFIED_NOTE
    assert mixed["position_from"] == list(CAMERAS) and np.linalg.norm(np.subtract(mixed["position"], POINT)) < 0.003
    assert np.allclose(mixed["views"][HEAD]["ray"]["origin"], np.array(elsewhere[HEAD]["world_from_camera"])[:3, 3], atol=1e-4)
    # a malformed matrix in the observation is not replaced by a constant
    obs["vision"][HEAD]["extrinsic_matrix"] = np.eye(3)
    broken, record = locate.serve(provider, params(), frame(obs))
    assert broken["views"][HEAD]["ray"] is None and broken["position_from"] == list(WRISTS) and HEAD in record["error"]


def test_the_constants_are_not_used_for_a_picture_of_another_size(start):
    obs = observation()
    width, height = rc.image_size(HEAD)
    obs["vision"][HEAD]["color"] = picture(HEAD, (width / 4, height / 4), size=(width // 2, height // 2))
    reply, record = locate.serve(locate.make(start(cameras="robot")), params(), frame(obs))
    assert reply["views"][HEAD]["found"] is True and reply["views"][HEAD]["ray"] is None
    assert reply["position_from"] == list(WRISTS) and np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003
    assert HEAD in record["error"] and f"{width}x{height}" in record["error"] and f"{width // 2}x{height // 2}" in record["error"]
    assert HEAD in reply["note"] and reply["note"].endswith(locate.UNVERIFIED_NOTE)


def test_a_wrist_camera_without_a_usable_arm_pose_is_left_out(start):
    provider = locate.make(start(cameras="robot"))
    without_right = {"left_ee_pose": STATE["left_ee_pose"]}
    reply, record = locate.serve(provider, params(), frame(observation(without_right)))
    assert reply["position_from"] == [HEAD, LEFT] and reply["views"][RIGHT]["ray"] is None and record["error"] is None
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 0.003 and reply["camera_parameters"] == "robot"
    malformed = {**STATE, "left_ee_pose": STATE["left_ee_pose"][:6]}
    reply, record = locate.serve(provider, params(), frame(observation(malformed)))
    assert reply["position_from"] == [HEAD, RIGHT] and LEFT in record["error"] and LEFT in reply["note"]
    # no state at all: the head camera alone gives a ray and no position; only the wrists: nothing to go on
    reply, _ = locate.serve(provider, params(), frame(observation(None)))
    assert reply["position"] is None and reply["views"][HEAD]["ray"] is not None and reply["camera_parameters"] == "robot"
    assert "two cameras" in reply["note"] and reply["note"].endswith(locate.UNVERIFIED_NOTE)
    reply, _ = locate.serve(provider, params(list(WRISTS)), frame(observation(None)))
    assert reply["camera_parameters"] == "absent" and reply["position"] is None and "verified" not in reply["note"]


def test_the_note_is_silent_once_verified_and_never_loses_the_warning_before(start, monkeypatch):
    made = {camera: rc.camera(camera, STATE) for camera in CAMERAS}
    found = {camera: [{"score": 0.9, "center_px": list(pinhole(made[camera], POINT)), "box_px": [0, 0, 1, 1], "area_px": 4}]
             for camera in CAMERAS}
    reply = locate.reading("a thing", 2, list(CAMERAS), found, made, robot=list(CAMERAS))
    assert reply["camera_parameters"] == "robot" and reply["note"] == locate.UNVERIFIED_NOTE
    assert np.linalg.norm(np.subtract(reply["position"], POINT)) < 1e-3
    failed = locate.reading("a thing", 2, list(CAMERAS), {}, made, error="x" * 2 * locate.MAX_NOTE_CHARS, robot=list(CAMERAS))
    assert failed["note"].endswith(locate.UNVERIFIED_NOTE) and "service" in failed["note"]
    assert len(failed["note"]) <= locate.MAX_NOTE_CHARS
    # without the word that they are the robot's, parameters count as the observation's, as before
    assert locate.reading("a thing", 2, list(CAMERAS), found, made)["camera_parameters"] == "observation"
    assert locate.reading("a thing", 2, list(CAMERAS), found, made)["note"] == ""
    monkeypatch.setattr(rc, "VERIFIED_IN_CALIBRATION_SCENE", True)
    assert locate.reading("a thing", 2, list(CAMERAS), found, made, robot=list(CAMERAS))["note"] == ""
    verified, _ = locate.serve(locate.make(start(cameras="robot")), params(), frame(observation()))
    assert verified["camera_parameters"] == "robot" and verified["note"] == "" and verified["position"] is not None


def test_the_configuration_takes_cameras_observation_or_robot():
    spec = {"provider": "general", "socket": "/run/s"}
    assert locate.validate_spec(spec) == {**spec, "seconds": locate.DEFAULT_SECONDS}  # absent stays absent
    assert locate.make(spec).camera_source == "observation"
    for word in ("observation", "robot"):
        checked = locate.validate_spec({**spec, "cameras": word})
        assert checked == {**spec, "seconds": locate.DEFAULT_SECONDS, "cameras": word}
        assert locate.validate_spec(checked) == checked and locate.make(checked).camera_source == word
    for bad in ("truth", "Robot", "", None, ["robot"], True, 1, {"robot": True}):
        with pytest.raises(ValueError):
            locate.validate_spec({**spec, "cameras": bad})


# --- the import boundary ----------------------------------------------------------------------------------------------------

def test_the_robot_cameras_load_no_old_perception_or_rescue_or_truth_module():
    code = "import json, sys\nimport oeh_policy.general.robot_cameras\nprint(json.dumps(sorted(sys.modules)))\n"
    done = subprocess.run([sys.executable, "-c", code], env=os.environ, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    loaded = json.loads(done.stdout)
    assert "oeh_policy.general.robot_cameras" in loaded and "numpy" in loaded
    banned = [name for name in loaded if name.startswith(("oeh_policy.rescue_", "oeh_policy.perception"))
              or name == "oeh_policy.sim_truth" or name.split(".")[0] in ("torch", "scipy", "cv2", "pyrualean")]
    assert banned == []
    ours = [name for name in loaded if name.startswith("oeh_policy.")]
    assert ours == ["oeh_policy.general", "oeh_policy.general.robot_cameras"]
