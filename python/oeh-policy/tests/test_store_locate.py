"""StoreLocator's wrist slot reading on synthetic pictures drawn from the published sizes (perception/store_assets.json) through the public
wrist camera: the rack's base and walls, and a closed laptop held standing under the hand, turned a known angle from the slot. The hand poses are
R08's (standard g1, rows 375 and 407: over the rack, then lower); the laptop 2 cm across the slot from the tool centre, so the rack shows
beside it as it did in R08's row 375 (here with the laptop under the tool centre it hides the rack: the skill then reads from beside it)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from oeh_policy.perception import pose_geometry as geo  # noqa: E402
from oeh_policy.perception import store_locate as sl  # noqa: E402

TABLE_RGB = (110, 62, 40)
BASE_RGB = (236, 236, 238)
WALL_RGB = (165, 100, 55)
FACE_RGB = (214, 214, 220)
EDGE_RGB = (25, 25, 28)
RACK = {"pos": [0.3377, -0.0965, 0.79], "yaw_deg": 78.84}
HAND_375 = [0.35426, -0.16149, 1.11514, 0.56142, -0.35676, 0.51587, 0.53982]
HAND_407 = [0.35358, -0.13451, 1.04142, 0.56424, -0.40694, 0.50593, 0.50997]
QUADS = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def _box(centre, rot, dims):
    """A box's 6 faces (4 world corners each), each with its outward axis (0 x, 1 y, 2 z)."""
    v = [np.asarray(centre) + rot @ np.array([sx * dims[0] / 2, sy * dims[1] / 2, sz * dims[2] / 2]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    return [([v[i] for i in quad], axis) for quad, axis in zip(QUADS, (0, 0, 1, 1, 2, 2))]


def _draw(view, image, faces):
    """Faces painted far to near (each face's middle depth)."""
    order = []
    for corners, colour in faces:
        rows, cols, depth = view.project(np.asarray(corners))
        if np.any(depth <= 0.01):
            continue
        order.append((-float(np.mean(depth)), np.stack([cols, rows], axis=1).astype(np.int32), colour))
    for _, poly, colour in sorted(order, key=lambda o: o[0]):
        cv2.fillConvexPoly(image, poly, colour)


def _scene(hand, plate_rel_deg, plate_across_m=0.0):
    """The wrist picture and the state: the rack at RACK, the closed laptop standing under the hand's tool centre (its hinge edge 2 cm over
    it), its long side ``plate_rel_deg`` off the slot's heading."""
    view = geo.wrist_view(hand)
    image = np.zeros((*geo.SHAPE, 3), np.uint8)
    image[:] = TABLE_RGB
    rz = geo.rz(RACK["yaw_deg"])
    p = np.asarray(RACK["pos"], dtype=float)
    slot = sl.assets()["slot"]
    faces = []
    base_c = p + rz @ np.array([0.0, 0.0, (slot["floor_z"] - 0.0244) / 2.0])
    faces += [(c, BASE_RGB) for c, _ in _box(base_c, rz, (0.137, 2 * slot["base_y"], slot["floor_z"] + 0.0244))]
    for side in (-1, 1):
        mid_y = side * (slot["inner_y_top"] + slot["outer_y_top"]) / 2.0
        wall_c = p + rz @ np.array([0.0, mid_y, (slot["top_z"] + slot["floor_z"]) / 2.0])
        faces += [(c, WALL_RGB) for c, _ in _box(wall_c, rz, (2 * slot["x"][1], slot["outer_y_top"] - slot["inner_y_top"], slot["top_z"] - slot["floor_z"]))]
    tcp = geo.tool_center(hand)
    plate = sl.assets()["plate"]
    rp = geo.rz(RACK["yaw_deg"] + plate_rel_deg)
    centre = tcp + rp @ np.array([0.0, plate_across_m, 0.0]) + np.array([0.0, 0.0, 0.02 - plate["depth"] / 2.0])
    faces += [(c, FACE_RGB if axis == 1 else EDGE_RGB) for c, axis in _box(centre, rp, (plate["width"], plate["thickness"], plate["depth"]))]
    _draw(view, image, faces)
    state = {"right_ee_pose": np.asarray(hand), "left_ee_pose": np.array([-0.2995, -0.3523, 0.9215, 0.707, 0.0, 0.0, 0.7072]),
             "right_ee_joint_state": np.array([0.2]), "left_ee_joint_state": np.array([1.0])}
    return image, state


class Source:
    def __init__(self, images):
        self.images = images

    def image(self, cam):
        return self.images.get(cam)

    def masks(self, name, cam):
        return []


def _locator(prior_error=(0.0, 0.0, 0.0)):
    loc = sl.StoreLocator()
    dx, dy, dyaw = prior_error
    loc.rack = {"pos": [RACK["pos"][0] + dx, RACK["pos"][1] + dy, RACK["pos"][2]], "yaw_deg": RACK["yaw_deg"] + dyaw, "confidence": 0.8, "t": 0,
                "from": "head"}
    return loc


def _slot(loc, t, hand, rel, across=-0.02):
    image, state = _scene(hand, rel, across)
    loc.observe(t, state, Source({"cam_right_wrist": image}))
    return loc.locate("slot", cameras=["cam_right_wrist"])


def test_line_heading_is_the_horizontal_lines_heading_from_the_camera_pose_alone():
    view = geo.wrist_view(HAND_375)
    tcp = geo.tool_center(HAND_375)
    for heading in (0.0, 35.0, 78.84, 120.0):
        d = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading)), 0.0])
        for z in (0.80, 0.85, 0.95):
            a, b = tcp + np.array([0.0, 0.02, z - tcp[2]]) - 0.05 * d, tcp + np.array([0.0, 0.02, z - tcp[2]]) + 0.05 * d
            rows, cols, _ = view.project(np.stack([a, b]))
            got = sl.line_heading(view, (cols[0], rows[0]), (cols[1], rows[1]))
            assert abs(sl.fold90(got - heading)) < 0.05


@pytest.mark.parametrize("rel", [3.5, -2.0, 0.0])
def test_the_held_laptops_heading_against_the_slot_beside_it(rel):
    out = _slot(_locator(), 375, HAND_375, rel)
    assert out is not None
    held = out["store"]["held"]
    assert held["classified"] == "seen"
    assert held["rel_yaw_deg"] == pytest.approx(rel, abs=0.4)
    assert sl.fold90(out["yaw"][0]["deg"] - RACK["yaw_deg"]) == pytest.approx(0.0, abs=0.4)


def test_a_head_reading_a_cm_and_3_degrees_off_does_not_move_the_reading():
    out = _slot(_locator((0.01, -0.01, 3.0)), 375, HAND_375, 3.5)
    assert out is not None and out["store"]["held"]["classified"] == "seen"
    assert out["store"]["held"]["rel_yaw_deg"] == pytest.approx(3.5, abs=0.4)


@pytest.mark.parametrize('across_error', [0.007, -0.007, 0.0])
def test_the_racks_place_across_the_slot_is_read_from_its_bases_edges(across_error):
    """Round 7: the head reading 7 mm off across the slot (random g0, rounds 3-6); the base's two long edges either side of the held laptop
    give the slot's middle, and the kept reading moves there."""
    a = math.radians(RACK["yaw_deg"])
    dx, dy = -math.sin(a) * across_error, math.cos(a) * across_error
    loc = _locator((dx, dy, 0.0))
    out = _slot(loc, 375, HAND_375, 2.0, across=-0.03)  # the laptop 3 cm aside: both edges of the base show
    held = out["store"]["held"]
    assert held["rack_across_m"] == pytest.approx(-across_error, abs=0.0015), held
    assert math.dist(out["pos"][:2], RACK["pos"][:2]) <= 0.0015 and math.dist(loc.rack["pos"][:2], RACK["pos"][:2]) <= 0.0015


def test_one_base_edge_alone_gives_no_place_across():
    lines = [{"off": 0.2, "base": np.array([[-0.05, 0.0265], [0.06, 0.0265]])}]
    assert sl.base_shift(lines) is None
    lines.append({"off": 0.1, "base": np.array([[-0.05, -0.0195], [0.06, -0.0195]])})  # a wall's foot, 46 mm from the edge: not the pair
    assert sl.base_shift(lines) is None
    lines.append({"off": 0.3, "base": np.array([[-0.05, -0.0335], [0.06, -0.0335]])})  # the other edge, 60 mm apart: 7 mm of a head error
    assert sl.base_shift(lines) is None
    lines[-1]["base"] = np.array([[-0.05, -0.0265 - 0.007], [0.06, -0.0265 - 0.007]])
    lines[0]["base"] = np.array([[-0.05, 0.0265 - 0.007], [0.06, 0.0265 - 0.007]])
    assert sl.base_shift(lines) == pytest.approx(-0.007 - sl.BASE_EDGE_BIAS_M, abs=1e-6)


def test_with_the_rack_hidden_the_wrists_last_heading_is_kept():
    loc = _locator()
    first = _slot(loc, 375, HAND_375, 3.5)
    assert first["store"]["held"]["classified"] == "seen"
    out = _slot(loc, 407, HAND_407, 1.0, across=0.0)  # lower, the laptop over the slot: the rack under it
    assert out is not None
    assert out["store"]["held"]["classified"] == "kept"
    assert out["store"]["held"]["rel_yaw_deg"] == pytest.approx(1.0, abs=0.5)


def test_the_rack_under_the_laptop_is_not_read_as_seen():
    out = _slot(_locator(), 375, HAND_375, 2.0, across=0.0)
    assert out is None or out["store"]["held"]["classified"] != "seen" or out["store"]["held"]["rel_yaw_deg"] == pytest.approx(2.0, abs=0.5)


def test_no_rack_reading_no_slot_reading():
    loc = sl.StoreLocator()
    image, state = _scene(HAND_375, 2.0)
    loc.observe(1, state, Source({"cam_right_wrist": image}))
    assert loc.locate("slot", cameras=["cam_right_wrist"]) is None


def test_line_segments_whichever_shape_the_detector_returns(monkeypatch):
    image, _ = _scene(HAND_375, 2.0, -0.02)
    flat = cv2.createLineSegmentDetector(0).detect(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))[0].reshape(-1, 4)

    class Flat:  # newer OpenCV builds return (N, 4), older (N, 1, 4)
        def detect(self, grey):
            return flat, None, None, None

    want = sl.segments(image)
    monkeypatch.setattr(sl.cv2, "createLineSegmentDetector", lambda *a: Flat())
    assert sl.segments(image) == want and want


def test_an_outline_only_heading_never_replaces_one_read_from_lines(monkeypatch):
    """std g2 l14, round 7c rep 3: the head reading at t=0 (lines, 99.4 degrees) was replaced at t=409, as the arm carried the laptop, by an
    outline-only one 23 degrees off whose middle had moved over 1 cm; the hand turned to it and the wrist lost the rack."""
    reads = {0: ((0.3139, -0.1197, 99.4), [(99.4, 5), (99.5, 3)]), 409: ((0.3147, -0.1071, 77.0), []), 500: ((0.3300, -0.1197, 99.0), [(99.0, 4), (99.1, 2)])}

    class Head:
        def image(self, cam):
            return np.zeros((*geo.SHAPE, 3), np.uint8)

    loc = sl.StoreLocator()
    monkeypatch.setattr(loc, "_masks", lambda name, cam="cam_head", floor=None: [(np.ones(geo.SHAPE, bool), 0.5)])
    monkeypatch.setattr(sl, "plane_points", lambda view, mask, z: np.tile([[0.32, -0.11, z]], (30, 1)))
    monkeypatch.setattr(sl, "rack_fit", lambda view, mask: (0.78, *reads[loc.t][0]))
    monkeypatch.setattr(sl, "rack_lines", lambda view, image, mask, yaw: reads[loc.t][1])
    away = {"left_ee_pose": [-0.3, 0.2, 1.1, *HAND_375[3:]], "right_ee_pose": [-0.3, -0.2, 1.1, *HAND_375[3:]]}  # hands far from the rack
    got = {}
    for t in (0, 409, 500):
        loc.observe(t, away, Head())
        got[t] = loc.locate("rack")
    assert got[0]["yaw"][0]["deg"] == pytest.approx(99.4, abs=0.2)
    assert got[409]["yaw"][0]["deg"] == pytest.approx(99.4, abs=0.2) and got[409]["note"].startswith("kept")
    assert got[500]["yaw"][0]["deg"] == pytest.approx(99.0, abs=0.2) and got[500]["note"].startswith("clear")  # a lined reading still moves it


@pytest.mark.parametrize("x, y, yaw", [(0.338, -0.096, 78.84), (0.313, -0.116, 94.6)])
def test_the_racks_outline_fit_from_the_head_camera(x, y, yaw):
    head = geo.head_view()
    whole = geo.Crop(0, geo.SHAPE[0], 0, geo.SHAPE[1])
    mask = sl._rack_silhouette(head, x, y, yaw, whole)
    iou, fx, fy, fyaw = sl.rack_fit(head, mask)
    assert iou > 0.9
    assert math.hypot(fx - x, fy - y) < 0.002
    assert abs(sl.fold90(fyaw - yaw)) < 1.0


def test_the_lid_width_reads_a_plate_turned_in_the_grip():
    """store_locate._lid_px: bright unsaturated pixels about the middle of the rows over the fingers; the wood around is saturated."""
    from oeh_policy.perception import store_locate as sl
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[...] = (120, 60, 30)  # wood
    img[:, 315:345] = (10, 10, 10)  # the plate's gripped edge
    plumb = sl.StoreLocator._lid_px(img)
    img[:, 280:315] = (230, 230, 225)  # the lid face beside it
    tilted = sl.StoreLocator._lid_px(img)
    assert plumb == 0 and tilted == 35
    assert plumb < sl.LID_SEEN_PX <= tilted
    assert round(sl.LID_DEG_PER_PX * (tilted - sl.LID_PX_LEVEL), 1) == 3.9


def test_each_step_of_a_long_attempt_sends_sam3_its_own_frame(tmp_path, monkeypatch):
    """Online the frame name was the attempt and step cut to 120 characters: on a campaign attempt's long path the step was cut and, a frame
    being written only when missing, every read after the first asked SAM3 about the first frame (fold and stack lines, 2026-11-02)."""
    from oeh_policy.perception import store_locate_service as svc
    long = '/root/wrs/oeh-campaign/campaign/ladder-L3SL-r1/policy-runtime/robodojo/store_laptop_and_headphones__random__g2__l0/attempt-0001'
    names = {svc.look_name(long, t) for t in (0, 116, 198)}
    assert len(names) == 3 and svc.look_name(long, 116) == svc.look_name(long, 116) and all(len(n) < 120 for n in names)
    assert svc.look_name(long.replace('g2', 'g1'), 116) != svc.look_name(long, 116)
    sent = []
    monkeypatch.setattr(svc, '_ask', lambda sock, request: sent.append(request['png_b64']) or {'candidates': {}})
    for t, shade in ((0, 40), (116, 200)):
        img = np.full((48, 64, 3), shade, dtype=np.uint8)
        svc.SharedSam3('/x.sock', str(tmp_path), {'cam_head': img}, sl.PROMPTS, svc.look_name(long, t)).masks('rack', 'cam_head')
    assert len(sent) == 2 and sent[0] != sent[1] and len(list(tmp_path.iterdir())) == 2


def test_an_open_hand_over_the_laptop_is_not_read_as_holding_it():
    """Round 4: the open hand risen 12 cm over the laptop it had let go into the rack read as holding it (5 of 15 standing laptops: "hand")."""
    from oeh_policy.perception import store_locate as sl
    locator = sl.StoreLocator()
    for opening, held in ((1.0, False), (0.27, True), (0.0, False)):
        locator.state = {'right_ee_joint_state': np.array([opening])}
        assert locator._closed('right') is held


class Masks(Source):
    def __init__(self, found):
        super().__init__({})
        self.found, self.asked = found, []

    def masks(self, name, cam):
        self.asked.append(name)
        return self.found.get(name, [])


def _box_mask(row, col, rows, cols):
    mask = np.zeros(geo.head_view().shape, bool)
    mask[int(round(row)):int(round(row)) + rows, int(round(col)):int(round(col)) + cols] = True
    return mask


def _px(point):
    r, c, _ = geo.head_view().project(np.asarray(point, dtype=float)[None])
    return float(r[0]), float(c[0])


CRADLE_AT = (-0.30, 0.03)  # within the layouts' stand region
HANDS = {"right_ee_pose": np.array([0.3005, -0.3523, 0.9215, 0.7072, 0.0, 0.0, -0.707]),
         "left_ee_pose": np.array([-0.2995, -0.3523, 0.9215, 0.707, 0.0, 0.0, 0.7072])}


def _pole_mask():
    z = sl.StoreLocator()._cradle_z()
    corner = [CRADLE_AT[0] - sl.POLE_TO_CRADLE_M[0], CRADLE_AT[1] - sl.POLE_TO_CRADLE_M[1], z - sl.POLE_BELOW_M]
    return _box_mask(*_px(corner), 60, 10)


def test_the_cradle_is_read_from_the_posts_top_corner_and_kept():
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    first = loc.locate("pole")
    assert np.allclose(first["store"]["cradle"][:2], CRADLE_AT, atol=0.004)
    loc.observe(200, HANDS, Masks({}))  # covered by the hand later: the first reading is kept
    assert loc.locate("pole")["store"]["cradle"] == first["store"]["cradle"]


def test_the_rack_prime_also_keeps_the_post():
    loc = sl.StoreLocator()
    source = Masks({"pole": [(_pole_mask(), 0.8)]})
    loc.observe(0, HANDS, source)
    loc.locate("rack")
    assert "pole" in source.asked and loc.pole is not None


@pytest.mark.parametrize("across", [-0.03, 0.0, 0.025])
def test_the_bands_top_on_the_contact_plane_reads_across_the_cradle(across):
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    cradle = loc.locate("pole")["store"]["cradle"]
    z = cradle[2] + 0.03
    top = [cradle[0], cradle[1] + across + sl.BRIDGE_READ_BIAS_M, z]
    r, c = _px(top)
    loc.observe(300, HANDS, Masks({"headset": [(_box_mask(r, c - 20, 50, 41), 0.9)]}))
    out = loc.locate("headset_hang", near=[cradle[0], cradle[1], z])
    assert abs(out["store"]["across_m"] - across) <= 0.004
    assert abs(out["store"]["along_m"]) <= 0.004


def test_no_post_no_hang_reading():
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({}))
    assert loc.locate("headset_hang") is None


def test_the_post_and_the_headphones_are_their_filled_boxes(monkeypatch):
    """out-ht1: rebuilt from colour, the thin post and the held headphones gave no mask at SAM3 scores 0.68-0.98."""
    from oeh_policy.perception import store_locate_service as svc
    monkeypatch.setattr(svc, "_ask", lambda sock, req: {"candidates": {p: [{"score": 0.9, "box": [100, 130, 170, 180], "area": 50}] for p in req["prompts"]}})
    monkeypatch.setattr(svc, "png_request", lambda path, prompts: {"prompts": list(prompts)})
    image = np.full((480, 640, 3), 120, np.uint8)
    source = svc.SharedSam3("/x.sock", "/tmp/oeh-test-looks", {"cam_head": image}, sl.PROMPTS, "t0")
    monkeypatch.setattr(svc.cv2, "imwrite", lambda *a, **k: True)
    for name in ("pole", "headset"):
        (mask, score), = source.masks(name, "cam_head")
        rows, cols = np.nonzero(mask)
        assert (rows.min(), cols.min(), rows.max(), cols.max()) == (100, 130, 169, 179) and score == 0.9
    assert source.masks("laptop", "cam_head") == []  # a flat grey box: no piece unlike its border, as before


def test_a_post_box_where_no_stand_can_be_is_passed_over_for_the_next():
    z = sl.StoreLocator()._cradle_z()
    far = _px([0.20, 0.0, z - sl.POLE_BELOW_M])  # on the table's other side
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_box_mask(*far, 60, 10), 0.95), (_pole_mask(), 0.7)]}))
    assert np.allclose(loc.locate("pole")["store"]["cradle"][:2], CRADLE_AT, atol=0.004)


def test_headphones_away_from_the_stand_are_not_read_for_the_hang():
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    cradle = loc.locate("pole")["store"]["cradle"]
    far = _px([0.10, -0.10, sl.TABLE_Z + 0.04])  # headphones still on the table, near the laptop
    loc.observe(300, HANDS, Masks({"headset": [(_box_mask(far[0], far[1] - 20, 40, 41), 0.97)]}))
    assert loc.locate("headset_hang", near=[cradle[0], cradle[1], cradle[2] + 0.03]) is None


def test_headphones_read_beside_a_kept_post_are_on_the_stand():
    """out-ht2: with the post kept, the headphones' reading took the post's cradle by a key it does not have and ended 2 of 7 trials."""
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    cradle = loc.locate("pole")["store"]["cradle"]
    r, c = _px(cradle)
    loc.observe(400, HANDS, Masks({"headset": [(_box_mask(r - 30, c - 20, 40, 41), 0.9)]}))
    assert loc.locate("headset")["store"]["place"] == "stand"


class CamMasks(Source):
    """Masks per camera: {(name, cam): [(mask, score)]}."""

    def __init__(self, found):
        super().__init__({})
        self.found = found

    def masks(self, name, cam):
        return self.found.get((name, cam), [])


def _side(across, bridge_up, post=True, score=0.9, yaw=0.0):
    """The kept post, then the right wrist camera looking at the cradle from the side with the bridge ``across`` and ``bridge_up`` over it."""
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    cradle = np.asarray(loc.locate("pole")["store"]["cradle"])
    right = np.asarray(geo.wrist_looking(cradle + [0.0, 0.0, 0.025], 0.28, 30.0, yaw))
    hands = dict(HANDS, right_ee_pose=right)
    view = geo.wrist_view(right)

    def box(centre, half_rows, half_cols):
        r, c, _ = view.project(np.asarray(centre, dtype=float)[None])
        mask = np.zeros(view.shape, bool)
        mask[max(0, int(round(r[0])) - half_rows):int(round(r[0])) + half_rows + 1, max(0, int(round(c[0])) - half_cols):int(round(c[0])) + half_cols + 1] = True
        return mask

    found = {("headset", "cam_right_wrist"): [(box(cradle + [0.0, across, bridge_up - 0.04], 40, 60), score)]}  # the box's middle 4 cm under the bridge
    if post:
        found[("pole", "cam_right_wrist")] = [(box(cradle + [-sl.POLE_TO_CRADLE_M[0], -sl.POLE_TO_CRADLE_M[1], -0.06], 30, 5), 0.8)]
    loc.observe(300, hands, CamMasks(found))
    return loc.locate("headset_side", cameras=["cam_right_wrist"])


@pytest.mark.parametrize("across", [-0.03, 0.0, 0.02])
@pytest.mark.parametrize("bridge_up", [0.012, 0.035])
def test_from_the_side_the_band_reads_across_whatever_its_height(across, bridge_up):
    """out-ht3: from the head camera a cm of height read 1.8 cm across; from the side the columns carry the across alone."""
    out = _side(across, bridge_up)
    assert out["store"]["across_from"] == "head cradle"
    assert abs(out["store"]["across_m"] - across) <= 0.003


def test_the_post_in_the_side_view_is_not_used():
    """out-hv2: the post's box in the wrist image sat 5 cm off; the kept cradle is the reference whether a post box is there or not."""
    assert _side(-0.02, 0.025, post=True)["store"]["across_m"] == _side(-0.02, 0.025, post=False)["store"]["across_m"]


def test_a_weak_headphones_box_counts_near_the_cradle_only():
    """Model B (white): its best box 0.08-0.48 (out-hv2). Over 0.3 and within 10 cm of the cradle it reads; farther, a box needs 0.5."""
    near = _side(0.02, 0.025, score=0.4)
    assert near["store"]["across_from"] == "head cradle, weak box" and abs(near["store"]["across_m"] - 0.02) <= 0.003
    assert _side(0.14, 0.025, score=0.4) is None
    assert abs(_side(0.14, 0.025, score=0.6)["store"]["across_m"] - 0.14) <= 0.005
    assert _side(0.02, 0.025, score=0.25) is None


def test_a_side_view_turned_toward_the_right_arm_reads_the_across_alike():
    """Round 4: the side view turned 25 degrees about the aim (the standard layouts' first pose is past the right arm's reach); the band's
    ray still meets the plane x = cradle x, so with the band over the cradle's x the across reads as from the straight view."""
    from oeh_policy import rescue_store as rs
    for across in (-0.02, 0.0, 0.015):
        straight, turned = _side(across, 0.03), _side(across, 0.03, yaw=rs.HANG_VIEW_YAW_DEG)
        assert turned is not None and abs(turned["store"]["across_m"] - straight["store"]["across_m"]) <= 0.003, (straight, turned)
        assert abs(turned["store"]["band_z"] - straight["store"]["band_z"]) <= 0.005


def test_no_headphones_in_the_side_view_no_reading():
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    loc.observe(300, HANDS, CamMasks({}))
    assert loc.locate("headset_side", cameras=["cam_right_wrist"]) is None


def test_the_hang_skills_side_view_pose_is_the_perceptions():
    """rescue_store keeps its own copy of the wrist mount (the worker imports no OpenCV); the camera must be where the reading assumes."""
    from oeh_policy import rescue_store as rs
    for target, (d, a, _, y) in [(t, v) for t in ([0.05, 0.10, 0.945], [-0.2, 0.15, 1.0]) for v in rs.HANG_VIEWS]:
        tcp, quat = rs._view_pose(target, d, a, y)
        link = np.asarray(geo.wrist_looking(target, d, a, y))
        assert np.allclose(tcp, link[:3] + geo.quat_matrix(link[3:]) @ geo.TCP_OFFSET, atol=1e-6)
        assert np.allclose(rs._rot(quat), geo.quat_matrix(link[3:]), atol=1e-6)


@pytest.mark.parametrize("along, up, elev", [(0.104, 0.052, 26.6), (0.104, 0.125, 50.2)])
def test_the_bands_top_over_the_left_tool_point_is_read_as_an_angle(along, up, elev):
    """Round 9: the hang read also says how high the band's top stands over the left tool point, in the vertical plane through that point
    across the gripper's approach: standard g0's leaning hold reads 26.5-26.9 degrees, the level holds about 50."""
    loc = sl.StoreLocator()
    loc.observe(0, HANDS, Masks({"pole": [(_pole_mask(), 0.8)]}))
    cradle = loc.locate("pole")["store"]["cradle"]
    quat = np.array([0.5905, -0.16092, 0.04156, 0.78974])  # the left hand at round 7's standard g0 hand-over
    ax = geo.quat_matrix(quat)[:, 0]
    n = np.array([ax[0], ax[1], 0.0]) / np.hypot(ax[0], ax[1])
    top = np.array([cradle[0] + 0.03, cradle[1] - 0.045, cradle[2]])
    tcp = top - along * np.cross([0.0, 0.0, 1.0], n) * -1.0 - np.array([0.0, 0.0, up])
    link = tcp - geo.quat_matrix(quat) @ geo.TCP_OFFSET
    r, c = _px(top)
    hands = dict(HANDS, left_ee_pose=np.concatenate([link, quat]))
    loc.observe(150, hands, Masks({"headset": [(_box_mask(r, c - 20, 50, 41), 0.9)]}))
    out = loc.locate("headset_hang", near=[cradle[0], cradle[1], cradle[2] + 0.025])
    assert out["store"]["hold_elev_deg"] == pytest.approx(elev, abs=1.5)
    down = np.concatenate([link, [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]])  # the gripper pointing straight down: no plane, no reading
    loc.observe(151, dict(HANDS, left_ee_pose=down), Masks({"headset": [(_box_mask(r, c - 20, 50, 41), 0.9)]}))
    assert "hold_elev_deg" not in loc.locate("headset_hang", near=[cradle[0], cradle[1], cradle[2] + 0.025])["store"]
