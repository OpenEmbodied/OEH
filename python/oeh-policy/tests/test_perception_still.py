"""StillReader on synthetic images: the T's yaw comes back with no earlier step to lean on, with part of it hidden, and from a head and a wrist view at once."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from oeh_policy.perception import pose_geometry as geo
from oeh_policy.perception.pose_still import StillReader, _footprint, _turned

from test_perception_pose import Masks, library_with_t


def scene(library, yaw, xy, state):
    item = library.of_label("t")[0]
    rot = geo.rz(yaw) @ next(iter(item.places.values()))
    pos = np.array([xy[0], xy[1], item.rest_z(rot)])
    views = geo.views_of({k: np.asarray(v, dtype=float) for k, v in state.items()})
    out = {}
    for cam, view in views.items():
        bounds = geo.mesh_bounds(view, item.vertices, rot, pos)
        if bounds is None:
            continue
        crop = geo.Crop(*bounds)
        mask = np.zeros(geo.SHAPE, dtype=bool)
        mask[crop.r0:crop.r1, crop.c0:crop.c1] = geo.silhouette(view, item.vertices, item.faces, rot, pos, crop)
        if mask.sum() >= 12:
            out[("t", cam)] = [(mask, 0.9)]
    return out


STATE = {"left_ee_pose": [-0.3, -0.35, 0.92, 0.707, 0.0, 0.0, 0.707], "right_ee_pose": [0.3, -0.35, 0.92, 0.707, 0.0, 0.0, 0.707],
         "left_ee_joint_state": [1.0], "right_ee_joint_state": [1.0]}


def read(library, by, near=None):
    reader = StillReader(["t"], library)
    reader.begin(0, STATE, Masks(by))
    return reader.read_object("t", near)


@pytest.mark.parametrize("yaw", (0.0, 37.0, 140.0, -100.0))
def test_any_yaw_needs_no_earlier_step(tmp_path, yaw):
    library = library_with_t(tmp_path)
    reading = read(library, scene(library, yaw, (0.1, -0.15), STATE), np.array([0.1, -0.15, 0.77]))
    assert abs(geo.wrap(reading["f3_heading"] - yaw)) < 5.0  # 40 pixels and a 5-degree scan: even a perfect mask can end 3.7 degrees off
    assert np.linalg.norm(np.array(reading["f3_pos"][:2]) - (0.1, -0.15)) < 0.006
    assert abs(geo.wrap(reading["f2_heading"] - yaw)) < 6.0


def test_a_mask_cut_by_half_still_gives_the_yaw(tmp_path):
    library = library_with_t(tmp_path)
    by = scene(library, 60.0, (0.05, -0.2), STATE)
    mask = by[("t", "cam_head")][0][0].copy()
    rows = np.nonzero(mask.any(axis=1))[0]
    mask[rows[len(rows) // 3 * 2]:] = False
    by[("t", "cam_head")] = [(mask, 0.9)]
    reading = read(library, by, np.array([0.05, -0.2, 0.77]))
    assert abs(geo.wrap(reading["f2_heading"] - 60.0)) < 30.0


def test_nothing_to_read_is_none(tmp_path):
    library = library_with_t(tmp_path)
    assert read(library, {}) is None


def test_footprint_turns_the_way_the_world_does(tmp_path):
    library = library_with_t(tmp_path)
    item = library.of_label("t")[0]
    attitude = next(iter(item.places.values()))
    base = _footprint(item, attitude, 0.002)
    turned = _turned(base, 90.0)
    direct = (_footprint(item, geo.rz(90.0) @ attitude, 0.002) > 0.5).astype(np.float32)
    assert (turned * direct).sum() / max(1.0, ((turned + direct) > 0).sum()) > 0.8
