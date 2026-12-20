"""locate on synthetic images: the shape skills read, both ways round with a clear margin, the cameras argument, what confidence does when the
view is blocked, and that no judgement of a rule is among the fields."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from oeh_policy.perception import pose_geometry as geo
from oeh_policy.perception import pose_shape_fit as shape
from oeh_policy.perception.pose_locate import Locator, confidence_of

from test_perception_pose import Masks, library_with_t
from test_perception_still import STATE, scene


def locator(library, by):
    out = Locator(["t"], library)
    out.observe(0, STATE, Masks(by))
    return out


def test_the_shape_skills_read(tmp_path):
    library = library_with_t(tmp_path)
    reading = locator(library, scene(library, 37.0, (0.1, -0.15), STATE)).locate("t", near=np.array([0.1, -0.15, 0.77]))
    assert np.linalg.norm(np.array(reading["pos"][:2]) - (0.1, -0.15)) < 0.006
    assert reading["views"] >= 1 and 0.0 <= reading["confidence"] <= 1.0 and isinstance(reading["note"], str)
    assert len(reading["yaw"]) == 2 and reading["yaw"][0]["score"] >= reading["yaw"][1]["score"]
    assert abs(geo.wrap(reading["yaw"][0]["deg"] - 37.0)) < 5.0
    assert abs(geo.wrap(reading["yaw"][1]["deg"] - 217.0)) < 40.0


def test_the_t_has_a_clear_margin_between_its_two_ways_round(tmp_path):
    library = library_with_t(tmp_path)
    reading = locator(library, scene(library, 140.0, (0.05, -0.2), STATE)).locate("t")
    assert reading["yaw"][0]["score"] - reading["yaw"][1]["score"] > 0.05


def test_it_judges_nothing(tmp_path):
    library = library_with_t(tmp_path)
    reading = locator(library, scene(library, 0.0, (0.1, -0.15), STATE)).locate("t")
    assert set(reading) == {"pos", "center", "yaw", "confidence", "views", "instance", "note"}


def test_cameras_limits_what_is_used(tmp_path):
    library = library_with_t(tmp_path)
    source = locator(library, scene(library, 20.0, (0.1, -0.15), STATE))
    assert source.locate("t", cameras=["cam_head"])["views"] == 1
    assert source.locate("t", cameras=["no_such_camera"]) is None


def test_nothing_seen_is_none(tmp_path):
    assert locator(library_with_t(tmp_path), {}).locate("t") is None


def test_crops_only_when_asked_and_with_the_image(tmp_path):
    image, by = t_scene((0.12, -0.2, 37.0), (-0.1, -0.15, -60.0))
    source = looked(library_with_t(tmp_path), image, by)
    assert "crops" not in source.locate("t")
    reading = source.locate("t", crops=True)
    assert "cam_head" in reading["crops"] and reading["crops"]["cam_head"].ndim == 3


@pytest.mark.parametrize("iou, visible, spread, expect", ((1.0, 1.0, 0.0, 1.0), (0.3, 1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0)))
def test_confidence_ends(iou, visible, spread, expect):
    assert confidence_of(iou, visible, spread) == pytest.approx(expect)


def test_confidence_falls_with_each_part():
    whole = confidence_of(0.8, 0.9, 0.0)
    assert confidence_of(0.6, 0.9, 0.0) < whole
    assert confidence_of(0.8, 0.4, 0.0) < whole
    assert confidence_of(0.8, 0.9, 0.015) < whole


# ---------------------------------------------------------------------------------------------- the shapes read from colour


class Painted(Masks):
    def __init__(self, image, by=None):
        super().__init__(by or {})
        self.picture = image

    def image(self, cam):
        return self.picture if cam == "cam_head" else None


def paint(image, view, outline, pose, heights, colour):
    whole = (0, geo.SHAPE[0], 0, geo.SHAPE[1])
    image[shape._cover(view, outline, pose, heights, whole, 2) > 0.5] = colour


def table():
    return np.full((*geo.SHAPE, 3), (60, 110, 60), dtype=np.uint8)


def t_scene(t_pose, pad_pose, colour=(190, 30, 30)):
    """The picture, and what SAM would answer in it."""
    view, image = geo.head_view(), table()
    whole = (0, geo.SHAPE[0], 0, geo.SHAPE[1])
    paint(image, view, shape.PAD_OUTLINE, pad_pose, (geo.TABLE_Z,), (150, 150, 150))
    paint(image, view, shape.T_OUTLINE, t_pose, (geo.TABLE_Z, shape.T_TOP), colour)
    t_mask = shape._cover(view, shape.T_OUTLINE, t_pose, (geo.TABLE_Z, shape.T_TOP), whole, 2) > 0.5
    pad_mask = (shape._cover(view, shape.PAD_OUTLINE, pad_pose, (geo.TABLE_Z,), whole, 2) > 0.5) & ~t_mask
    return image, {("t", "cam_head"): [(t_mask, 0.9)], ("target_t", "cam_head"): [(pad_mask, 0.9)]}


def looked(library, image, by):
    source = Locator(["t", "target_t"], library)
    source.observe(0, STATE, Painted(image, by))
    return source


@pytest.mark.parametrize("colour", ((190, 30, 30), (20, 40, 230), (200, 200, 40)))
def test_the_t_comes_back_in_the_colour_it_was_first_seen_in(tmp_path, colour):
    image, by = t_scene((0.12, -0.2, 37.0), (-0.1, -0.15, -60.0), colour)
    reading = looked(library_with_t(tmp_path), image, by).locate("t")
    assert np.linalg.norm(np.array(reading["pos"][:2]) - (0.12, -0.2)) < 0.002 and abs(geo.wrap(reading["yaw"][0]["deg"] - 37.0)) < 1.5
    assert reading["pos"][2] == pytest.approx(geo.TABLE_Z + 0.0075) and reading["confidence"] > 0.9 and reading["views"] == 1
    assert reading["yaw"][0]["score"] - reading["yaw"][1]["score"] > 0.2
    assert set(reading) == {"pos", "center", "yaw", "confidence", "views", "instance", "note"}


def test_the_pad_comes_back_with_the_t_taken_out(tmp_path):
    image, by = t_scene((0.15, -0.2, 10.0), (-0.1, -0.15, -60.0))
    reading = looked(library_with_t(tmp_path), image, by).locate("target_t")
    assert np.linalg.norm(np.array(reading["pos"][:2]) - (-0.1, -0.15)) < 0.002 and abs(geo.wrap(reading["yaw"][0]["deg"] + 60.0)) < 1.5


def test_the_colour_outlasts_the_first_look(tmp_path):
    library = library_with_t(tmp_path)
    image, by = t_scene((0.12, -0.2, 37.0), (-0.1, -0.15, -60.0))
    source = looked(library, image, by)
    moved, _ = t_scene((-0.05, -0.1, 150.0), (-0.1, -0.15, -60.0))
    source.observe(1, STATE, Painted(moved))
    reading = source.locate("t")
    assert np.linalg.norm(np.array(reading["pos"][:2]) - (-0.05, -0.1)) < 0.002


def two_toned_t(pose, top, sides):
    view, image = geo.head_view(), table()
    whole = (0, geo.SHAPE[0], 0, geo.SHAPE[1])
    paint(image, view, shape.T_OUTLINE, pose, (geo.TABLE_Z, shape.T_TOP), sides)
    paint(image, view, shape.T_OUTLINE, pose, (shape.T_TOP,), top)
    return image, {("t", "cam_head"): [(shape._cover(view, shape.T_OUTLINE, pose, (geo.TABLE_Z, shape.T_TOP), whole, 2) > 0.5, 0.9)]}


def test_a_pale_top_at_the_first_look_does_not_lose_the_sides_later(tmp_path):
    pale, normal, sides = (225, 130, 120), (200, 40, 40), (130, 15, 15)
    image, by = two_toned_t((0.12, -0.2, 37.0), pale, sides)
    source = Locator(["t"], library_with_t(tmp_path))
    source.observe(0, STATE, Painted(image, by))
    moved, _ = two_toned_t((-0.05, -0.1, 150.0), normal, sides)
    source.observe(1, STATE, Painted(moved))
    reading = source.locate("t")
    assert np.linalg.norm(np.array(reading["pos"][:2]) - (-0.05, -0.1)) < 0.0015 and source.detail["iou"] > 0.9


def test_a_pad_out_of_sight_is_not_read_from_what_sam_offers(tmp_path):
    image, by = t_scene((0.12, -0.2, 37.0), (-0.1, -0.15, -60.0))
    source = looked(library_with_t(tmp_path), image, by)
    source.observe(1, STATE, Painted(table(), {("target_t", "cam_head"): by[("t", "cam_head")]}))
    assert source.locate("target_t") is None


def test_a_blocked_t_says_so(tmp_path):
    image, by = t_scene((0.12, -0.2, 37.0), (-0.1, -0.15, -60.0))
    source = looked(library_with_t(tmp_path), image, by)
    blocked = image.copy()
    rows, cols, _ = geo.head_view().project(np.array(((0.12, -0.2, shape.T_TOP),)))
    blocked[int(rows[0]) - 30:int(rows[0]) + 30, int(cols[0]):int(cols[0]) + 40] = (10, 10, 10)
    source.observe(1, STATE, Painted(blocked))
    reading = source.locate("t")
    assert reading is None or reading["confidence"] < 1.0


def test_the_box_from_its_near_wall():
    view = geo.head_view()
    image = table()
    centre, along = (0.05, -0.03), 6.0
    rect = np.array(((-0.0965, -0.084), (0.0965, -0.084), (0.0965, 0.086), (-0.0965, 0.086)))
    paint(image, view, rect, (centre[0], centre[1], along), (geo.TABLE_Z, geo.TABLE_Z + 0.1), (200, 160, 110))
    reading = shape.read_box(view, image)
    assert reading["how"] == "colour" and abs(reading["along_deg"] - along) < 1.5
    assert np.linalg.norm(np.array((reading["x"], reading["y"])) - centre) < 0.008


def test_no_box_colour_no_reading():
    assert shape.read_box(geo.head_view(), table()) is None
