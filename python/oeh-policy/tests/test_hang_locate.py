"""The hang locate on masks drawn from the published outlines at known poses (perception/hang_locate.py): the tree's pose and pegs, a mug's position
and handle heading upright on the table, a mug off the table at a peg or in a hand. The poses below are standard g0 l0's layout (an offline label)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # the node's CPU test venv has no cv2, as test_perception_locate

from oeh_policy import rescue_locate  # noqa: E402
from oeh_policy.perception import hang_locate as hl  # noqa: E402
from oeh_policy.perception import hang_locate_service as hs  # noqa: E402
from oeh_policy.perception import pose_geometry as geo  # noqa: E402

FULL = (0, 0, 480, 640)
HOME = {"left_ee_pose": [-0.3, -0.3516, 0.9209, 0.7085, -0.0014, 0.0014, 0.7057], "right_ee_pose": [0.3012, -0.3525, 0.9209, 0.7071, -0.0015, 0.0026, 0.7071],
        "left_ee_joint_state": [1.0], "right_ee_joint_state": [1.0]}
RACK = ("00000", (0.1422, 0.0051, 0.9394), -22.73)
MUGS = [("00008", (-0.4224, -0.0113, 0.7993), 18.48), ("00005", (-0.1175, -0.1506, 0.7993), 118.39), ("00007", (0.3227, -0.1640, 0.7993), 102.77)]


def _view(state=HOME):
    return geo.views_of({k: np.asarray(v, dtype=float) for k, v in state.items()})["cam_head"]


def _rack_mask():
    mugs, holders = hl.assets()
    name, pos, yaw = RACK
    return hl.render(_view(), holders[name]["groups"], geo.rz(yaw), np.asarray(pos), FULL)


def _mug_mask(name, pos, yaw, view=None):
    mugs, _ = hl.assets()
    m = mugs[name]
    return hl.render(view or _view(), [m["body"], m["handle_pts"]], geo.rz(yaw), np.asarray(pos), FULL)


class Source:
    def __init__(self, masks):
        self.masks_by = masks

    def image(self, cam):
        return np.zeros((480, 640, 3), np.uint8)

    def masks(self, name, cam):
        return [m if isinstance(m, tuple) else (m, 0.8) for m in self.masks_by.get((name, cam), [])]


def test_the_tree_is_found_with_its_pegs_and_only_the_x_pegs_score():
    _, holders = hl.assets()
    fit = hl.fit_rack(_view(), _rack_mask(), holders)
    assert fit["model"] == RACK[0]
    assert math.dist(fit["pos"][:2], RACK[1][:2]) < 0.005
    assert abs(geo.wrap(fit["yaw"] - RACK[2])) < 4.0
    hooks = hl.hooks_of(holders[fit["model"]], fit["pos"], fit["yaw"])
    assert len(hooks) == 6 and sum(h["scoring"] for h in hooks) == 4
    for h in hooks:
        if h["scoring"]:
            heading = math.degrees(math.atan2(h["dir"][1], h["dir"][0]))
            assert min(abs(geo.wrap(heading - RACK[2])), abs(geo.wrap(heading - RACK[2] - 180))) < 5.0


@pytest.mark.parametrize("name,pos,yaw", MUGS[1:])
def test_a_mug_upright_on_the_table_gives_its_place_and_handle(name, pos, yaw):
    mugs, _ = hl.assets()
    fit = hl.fit_mug(_view(), _mug_mask(name, pos, yaw), mugs)
    assert fit["iou"] > hl.TABLE_FIT
    assert math.dist(fit["pos"][:2], pos[:2]) < 0.008
    assert abs(geo.wrap(fit["yaw"] - yaw)) < 10.0


@pytest.mark.slow  # 67 s of image work on the two-CPU CI runner
def test_the_locator_answers_mugs_rack_and_the_mug_near_a_place():
    masks = {("rack", "cam_head"): [_rack_mask()], ("mug", "cam_head"): [_mug_mask(*m) for m in MUGS[1:]]}
    loc = hl.HangLocator()
    loc.observe(0, HOME, Source(masks))
    every = loc.locate("mugs")
    assert len(every["items"]) == 2 and all(i["place"] == "table" for i in every["items"])
    one = loc.locate("mug", near=[0.30, -0.16, 0.8])
    assert math.dist(one["pos"][:2], MUGS[2][1][:2]) < 0.01
    for key in ("pos", "yaw", "confidence", "views", "instance", "note", "axis", "r_body", "height", "hole_radial", "hole_z", "handle"):
        assert key in one
    rack = loc.locate("rack")
    assert rack["instance"] == "holder 00000" and len(rack["hooks"]) == 6
    assert not any(h["occupied"] for h in rack["hooks"])


@pytest.mark.slow  # 23 s of image work on the two-CPU CI runner
def test_a_mug_hanging_at_a_peg_is_read_at_that_peg_and_the_peg_occupied():
    _, holders = hl.assets()
    hooks = hl.hooks_of(holders[RACK[0]], np.asarray(RACK[1]), RACK[2])
    peg = hooks[0]
    mugs, _ = hl.assets()
    pos, yaw = hl.hanging_poses(mugs["00005"], peg)[0]  # handle across the peg, away from the robot, as hang_mug_obs leaves it
    masks = {("rack", "cam_head"): [_rack_mask()], ("mug", "cam_head"): [_mug_mask("00005", pos, yaw)]}
    loc = hl.HangLocator()
    loc.observe(0, HOME, Source(masks))
    mug = loc.locate("mugs")["items"][0]
    assert mug["place"] == "hook 0" and mug["scoring_hook"] is True
    assert loc.locate("rack")["hooks"][0]["occupied"] is True


def test_a_mug_at_a_raised_gripper_is_in_that_hand():
    state = dict(HOME)
    tcp = np.array([0.25, -0.15, 0.95])
    quat = HOME["right_ee_pose"][3:]
    link = tcp - geo.quat_matrix(quat) @ geo.TCP_OFFSET
    state["right_ee_pose"] = [*link, *quat]
    state["right_ee_joint_state"] = [0.43]  # closed on something
    masks = {("mug", "cam_head"): [_mug_mask("00005", (0.25, -0.15, 0.93), 90.0)]}
    loc = hl.HangLocator()
    loc.observe(0, state, Source(masks))
    mug = loc.locate("mugs")["items"][0]
    assert mug["place"] == "hand" and mug["arm"] == "right"


@pytest.mark.slow  # 27 s of image work on the two-CPU CI runner
def test_a_mug_hanging_on_a_low_peg_is_not_read_as_standing_behind_the_tree():
    """From the head camera alone the hanging mug's outline also fits a mug standing behind the tree (IoU above 0.9); there it would overlap the
    tree's foot, so it cannot stand there."""
    _, holders = hl.assets()
    mugs, _ = hl.assets()
    for k in (0, 1):
        peg = hl.hooks_of(holders[RACK[0]], np.asarray(RACK[1]), RACK[2])[k]
        pos, yaw = hl.hanging_poses(mugs["00008"], peg)[0]
        masks = {("rack", "cam_head"): [_rack_mask()], ("mug", "cam_head"): [_mug_mask("00008", pos, yaw)]}
        loc = hl.HangLocator()
        loc.observe(0, HOME, Source(masks))
        mug = loc.locate("mugs")["items"][0]
        assert mug["place"] == f"hook {k}" and mug["table_iou"] > 0.85


def test_unknown_labels_are_refused():
    loc = hl.HangLocator()
    loc.observe(0, HOME, Source({}))
    with pytest.raises(ValueError):
        loc.locate("target_t")
    assert loc.locate("mugs") is None and loc.locate("rack") is None


def test_the_client_passes_the_hang_fields_but_not_instance():
    for key in ("items", "place", "hooks", "axis", "hole_radial", "outline"):
        assert key in rescue_locate.READING_MORE
    assert "instance" not in rescue_locate.READING_MORE


def test_a_box_from_sam3_becomes_the_mask_of_what_differs_from_its_border():
    image = np.full((60, 60, 3), 120, np.uint8)
    image[20:40, 25:45] = (230, 200, 20)
    mask = hs.box_mask(image, (18, 22, 42, 48), 400)
    assert mask is not None and mask.sum() == 400 and mask[30, 30]
    assert hs.box_mask(image, (18, 22, 42, 48), 2000) is None


def _painted_tree(name, pos, yaw):
    """A head image: dark table, the tree in pale wood (its foot and pole as the outline, its pegs as 5 px lines along their centre lines)."""
    _, holders = hl.assets()
    h = holders[name]
    image = np.full((480, 640, 3), (90, 40, 25), np.uint8)
    image[hl.render(_view(), h["groups"], geo.rz(yaw), np.asarray(pos), FULL)] = (225, 190, 140)
    for p in h["pegs"]:
        rows, cols, _ = _view().project(np.array([p["root"], p["cap"]]) @ geo.rz(yaw).T + np.asarray(pos))
        cv2.line(image, (int(cols[0]), int(rows[0])), (int(cols[1]), int(rows[1])), (225, 190, 140), 5)
    return image


@pytest.mark.parametrize("yaw", [-22.73, 5.0, 24.0])
def test_the_trees_heading_comes_from_its_pegs(yaw):
    _, holders = hl.assets()
    name, pos, _ = RACK
    got = hl.refine_rack(_view(), _painted_tree(name, pos, yaw), holders[name], np.asarray(pos) + np.array([0.003, -0.003, 0.0]))
    assert got is not None and abs(got[0] - yaw) <= 3.0 and got[1] <= hl.PEG_SURE_PX


def _over(axis, height, yaw=-90.0):
    """The arm's state with the tool centre where hang_mug_obs looks from (rescue_hang._look_closer)."""
    from oeh_policy import rescue_hang as rh
    at = np.asarray(axis) + rh.LOOK_SIDE_M * rh._unit2(yaw + 90.0)
    quat = np.asarray(rh._tool(yaw))
    tcp = np.array([at[0], at[1], geo.TABLE_Z + height + rh.LOOK_UP_M])
    state = dict(HOME)
    state["right_ee_pose"] = [*(tcp - geo.quat_matrix(quat) @ geo.TCP_OFFSET), *quat]
    return state


def test_a_wrist_looking_down_reads_the_handle():
    mugs, _ = hl.assets()
    name, pos, yaw = MUGS[2]
    m = mugs[name]
    axis = np.asarray(pos[:2]) + geo.rz(yaw)[:2, 0] * m["axis_x"]
    state = _over(axis, 2 * m["half_z"])
    wrist = geo.views_of({k: np.asarray(v, dtype=float) for k, v in state.items()})["cam_right_wrist"]
    masks = {("mug", "cam_right_wrist"): [_mug_mask(name, pos, yaw, view=wrist)]}
    loc = hl.HangLocator()
    loc.observe(0, state, Source(masks))
    got = loc.locate("mug", cameras=["cam_right_wrist"], near=[*(axis + 0.01), 0.8])
    assert got["place"] == "table" and got["camera"] == "cam_right_wrist"
    assert abs(geo.wrap(got["yaw"][0]["deg"] - yaw)) < 5.0 and math.dist(got["axis"], axis) < 0.005


@pytest.mark.slow  # 48 s of image work on the two-CPU CI runner
def test_more_mugs_than_the_task_has_keeps_the_three_sam3_is_surest_of():
    look_alike = (_mug_mask("00007", (0.50, 0.0, 0.7993), 60.0), 0.21)  # HangTrial v2: a ball read as a mug at SAM3 0.21
    masks = {("rack", "cam_head"): [_rack_mask()], ("mug", "cam_head"): [_mug_mask(*m) for m in MUGS] + [look_alike]}
    loc = hl.HangLocator()
    loc.observe(0, HOME, Source(masks))
    items = loc.locate("mugs")["items"]
    assert len(items) == 3 and all(math.dist(i["pos"][:2], (0.50, 0.0)) > 0.1 for i in items)
