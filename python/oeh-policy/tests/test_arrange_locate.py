"""arrange_largest_number's digit and pad locate on a synthetic head image: digits and pads drawn from their published outlines
at known poses, read back through ArrangeLocator as the service calls it (masks for the first look only)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # the perception package needs it; the node's CPU test venv has none

from oeh_policy.perception import arrange_locate as al  # noqa: E402
from oeh_policy.perception import digit_locate as dl  # noqa: E402
from oeh_policy.perception import pose_geometry as geo  # noqa: E402
from oeh_policy.perception import pose_shape_fit as shape  # noqa: E402

TABLE, DIGIT, PAD = (120, 70, 40), (40, 60, 220), (225, 200, 160)
HOME = {"left_ee_pose": [-0.3, -0.35, 0.92, 0.707, 0.0, 0.0, 0.707], "right_ee_pose": [0.3, -0.35, 0.92, 0.707, 0.0, 0.0, 0.707],
        "left_ee_joint_state": [1.0], "right_ee_joint_state": [1.0]}
PADS = [(-0.1275 + 0.085 * k, -0.0975) for k in range(4)]
DIGITS = [(7, -0.25, -0.18, 20.0, True), (2, 0.12, -0.20, -35.0, True), (9, 0.28, -0.12, 5.0, True), (5, -0.05, -0.22, 150.0, False)]


def disc():
    return np.array([(dl.PAD_RADIUS * math.cos(a), dl.PAD_RADIUS * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)])


def scene(glyphs, digits=DIGITS):
    view, whole = geo.head_view(), (0, geo.SHAPE[0], 0, geo.SHAPE[1])
    image = np.zeros(geo.SHAPE + (3,), np.uint8) + np.array(TABLE, np.uint8)
    masks = {"pad": [], "digit": []}
    for x, y in PADS:
        m = shape._cover(view, disc(), (x, y, 0.0), (geo.TABLE_Z, geo.TABLE_Z + 0.005), whole, 2) > 0.5
        image[m] = PAD
        masks["pad"].append((m, 0.9))
    for value, x, y, deg, up in digits:
        g = glyphs[value]
        m = dl.cover(view, g, (x, y, deg), not up, geo.TABLE_Z, whole, 2) > 0.5
        image[m] = DIGIT
        masks["digit"].append((m, 0.9))
    return image, masks


class Source:
    def __init__(self, image, masks):
        self.images, self.mask_sets = {"cam_head": image, "cam_left_wrist": image * 0, "cam_right_wrist": image * 0}, masks

    def image(self, cam):
        return self.images[cam]

    def masks(self, name, cam):
        return self.mask_sets.get(name, []) if cam == "cam_head" else []


@pytest.fixture(scope="module")
def glyphs():
    return dl.load_glyphs()


@pytest.fixture(scope="module")
def located(glyphs):
    image, masks = scene(glyphs)
    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Source(image, masks))
    return locator


def test_glyph_data_has_every_value(glyphs):
    assert sorted(glyphs) == list(range(10))
    assert all(0.006 < g.half < 0.009 for g in glyphs.values())
    assert sum(len(h) for _, h in glyphs[8].parts) == 2 and sum(len(h) for _, h in glyphs[1].parts) == 0


def test_pads_left_to_right(located):
    row = located.locate("pads")
    assert row is not None and len(row["items"]) == 4
    for item, (x, y) in zip(row["items"], PADS):
        assert math.dist(item["pos"][:2], (x, y)) < 0.003, item
    assert set(row["items"][0]) >= {"pos", "center", "yaw", "confidence", "views", "instance", "note"}
    assert located.locate("pad 2")["pos"] == row["items"][2]["pos"] and located.locate("pad 9") is None


def test_digit_with_value_known(located):
    for value, x, y, deg, up in DIGITS:
        r = located.locate(f"digit {value}", near=[x + 0.01, y - 0.01, geo.TABLE_Z])
        assert r is not None and r["value"] == value
        assert math.dist(r["pos"][:2], (x, y)) < 0.004, (value, r["pos"])
        assert abs(geo.wrap(r["yaw"][0]["deg"] - deg)) < 8.0, (value, r["yaw"])
        assert r["face_up"] == up and r["views"] == 1 and 0.0 <= r["confidence"] <= 1.0


def test_digit_value_remembered(located):
    first = located.locate("digit 7", near=[-0.25, -0.18, geo.TABLE_Z])
    again = located.locate("digit 7")
    assert again["pos"] == first["pos"]


def test_digits_list_and_unknown_value(located):
    items = located.locate("digits")["items"]
    assert len(items) == len(DIGITS)
    for value, x, y, deg, up in DIGITS:
        nearest = min(items, key=lambda r: math.dist(r["pos"][:2], (x, y)))
        assert math.dist(nearest["pos"][:2], (x, y)) < 0.008
        assert any(e["value"] == value for e in nearest["values"]), (value, nearest["values"])


def test_nothing_learned_reads_nothing(glyphs):
    image, _ = scene(glyphs)
    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Source(image, {}))
    assert locator.locate("digits") is None  # no digit colour without a mask
    pads = locator.locate("pads")  # round 8: the pad row needs no mask, the layout rule reads it from the image
    assert len(pads["items"]) == 4 and locator.detail["row_by"] == "layout" and all(abs(p["pos"][1] - PADS[0][1]) <= 0.004 for p in pads["items"])


def test_the_fallback_prompts_teach_the_digit_colour_only_when_the_digit_prompts_teach_nothing(glyphs):
    image, masks = scene(glyphs)
    asked = []

    class Asked(Source):
        def masks(self, name, cam):
            asked.append(name)
            return super().masks(name, cam)

    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Asked(image, {"pad": masks["pad"], "digit more": masks["digit"]}))  # round 1 standard g1: no digit answer
    assert locator.flat_colours.get("digit") and "digit more" in asked and locator.locate("digits") is not None
    asked.clear()
    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Asked(image, masks))
    assert "digit more" not in asked and locator.flat_colours.get("digit")


def test_unknown_label_refused(located):
    with pytest.raises(ValueError):
        located.locate("box")


def test_digit_face_up_only(located):
    r = located.locate("digit 7 up", near=[-0.25, -0.18, geo.TABLE_Z])
    assert r["face_up"] is True and math.dist(r["pos"][:2], (-0.25, -0.18)) < 0.004
    assert all(e["face_up"] for e in r["values"])
    with pytest.raises(ValueError):
        located.locate("digit 7 down")


def test_first_look_keeps_only_masks_shaped_like_the_object(glyphs):
    image, masks = scene(glyphs)
    view = geo.head_view()
    square = np.zeros(geo.SHAPE, bool)
    square[300:312, 100:112] = True  # digit-sized in pixels, not a digit's outline
    kept = al.first_look_masks(view, glyphs, "digit", [(square, 0.9)] + masks["digit"])
    assert len(kept) == len(DIGITS) and not any((k & square).any() for k in kept)
    assert len(al.first_look_masks(view, glyphs, "pad", masks["pad"] + [(square, 0.9)])) == len(PADS)


def test_box_mask_rebuilds_a_candidate_inside_its_box(glyphs):
    from oeh_policy.perception import arrange_locate_service as svc
    image, masks = scene(glyphs)
    truth = masks["digit"][0][0]
    rows, cols = np.nonzero(truth)
    box = [int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1]
    rebuilt = svc.box_mask(image, box, int(truth.sum()))
    assert rebuilt is not None and (rebuilt & truth).sum() / (rebuilt | truth).sum() > 0.9
    assert svc.box_mask(image, box, 10 * int(truth.sum())) is None


def _without_pads(glyphs, hidden):
    image, masks = scene(glyphs)
    view, whole = geo.head_view(), (0, geo.SHAPE[0], 0, geo.SHAPE[1])
    for k in hidden:
        x, y = PADS[k]
        image[shape._cover(view, disc(), (x, y, 0.0), (geo.TABLE_Z, geo.TABLE_Z + 0.005), whole, 2) > 0.5] = TABLE
    return image, masks


def test_covered_pads_are_remembered_and_unseen_ones_placed_by_the_row(glyphs):
    image, masks = scene(glyphs)
    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Source(image, masks))
    first = locator.locate("pads")["items"]
    covered, _ = _without_pads(glyphs, (1, 2))
    locator.observe(10, HOME, Source(covered, {}))
    later = locator.locate("pads")["items"]
    assert len(later) == 4 and [i["pos"] for i in later] == [i["pos"] for i in first]
    assert "not seen now" in later[1]["note"] and "not seen now" not in later[0]["note"]

    fresh = al.ArrangeLocator()
    partial, masks = _without_pads(glyphs, (1, 2))
    fresh.observe(0, HOME, Source(partial, {"pad": [masks["pad"][0], masks["pad"][3]], "digit": masks["digit"]}))
    row = fresh.locate("pads")["items"]
    assert len(row) == 4 and "never seen" in row[1]["note"]
    for item, (x, y) in zip(row, PADS):
        assert math.dist(item["pos"][:2], (x, y)) < 0.004


def test_pads_the_colour_cannot_tell_from_the_table_come_from_the_first_look_masks(glyphs):
    # round 6 random g2 l8: under a tinted light the pad colour learned was the table's; SAM3's masks still showed the four discs
    image, masks = scene(glyphs)
    view, whole = geo.head_view(), (0, geo.SHAPE[0], 0, geo.SHAPE[1])
    for x, y in PADS:
        image[shape._cover(view, disc(), (x, y, 0.0), (geo.TABLE_Z, geo.TABLE_Z + 0.005), whole, 2) > 0.5] = TABLE
    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Source(image, {"pad": masks["pad"] * 3, "digit": masks["digit"]}))  # three prompts, the same discs
    assert len(locator.first_pads) == 4
    row = locator.locate("pads")["items"]
    assert len(row) == 4 and all("first look" in item["note"] for item in row)
    for item, (x, y) in zip(row, PADS):
        assert math.dist(item["pos"][:2], (x, y)) < 0.004
    locator.observe(30, HOME, Source(image, {}))  # later looks: still there
    assert [i["pos"] for i in locator.locate("pads")["items"]] == [i["pos"] for i in row]


def test_the_lettered_read_keeps_only_letters_that_mark_a_shape_and_single_digits(monkeypatch):
    from oeh_policy.perception import digit_read
    shapes = {'A': {'pos': [-0.2, -0.1]}, 'B': {'pos': [0.1, -0.2]}, 'C': {'pos': [0.3, -0.15]}}
    assert digit_read.parse('thinking {"x": 1}\n{"A": 7, "B": "2", "D": 4, "C": 12}', shapes) == {'A': 7, 'B': 2}
    assert digit_read.parse('no json here', shapes) is None
    asked = []

    def ask(path, account, seconds=0):
        asked.append(account)
        if account == 'review-1':
            return {'text': '', 'usage': None, 'wall_s': 3.0, 'rc': 1, 'err': 'Selected model is at capacity'}
        return {'text': '{"A": 7, "C": 1}', 'usage': {'input_tokens': 900, 'output_tokens': 40}, 'wall_s': 21.5, 'rc': 0, 'err': ''}

    monkeypatch.setattr(digit_read, 'ask', ask)
    reading = digit_read.read(shapes, '/tmp/x.png', ('review-1', 'review-6'), 0.765)
    assert [(i['value'], i['letter'], i['pos']) for i in reading['items']] == [(7, 'A', [-0.2, -0.1, 0.765]), (1, 'C', [0.3, -0.15, 0.765])]
    judge = reading['judge']
    assert asked == ['review-1', 'review-6'] * 2 and judge['account'] == 'review-6' and judge['calls'] == 4 and len(judge['replies']) == 2  # two reads that agree
    assert judge['failed'][0] == {'account': 'review-1', 'error': 'Selected model is at capacity', 'wall_s': 3.0} and judge['usage']['input_tokens'] == 1800
    none = digit_read.read(shapes, '/tmp/x.png', (), 0.765)
    assert none['items'] == [] and none['judge']['error'] == 'the service has no --read-accounts' and none['judge']['calls'] == 0
    assert digit_read.read({}, '/tmp/x.png', ('review-1',), 0.765)['judge']['error'] == 'no digit shape to letter'
    failed = digit_read.read(shapes, '/tmp/x.png', ('review-1',), 0.765)
    assert failed['items'] == [] and failed['judge']['error'] == 'no login answered' and failed['confidence'] == 0.0 and failed['judge']['calls'] == 1


def test_a_letter_gets_the_digit_two_of_three_reads_give_it_and_two_reads_that_agree_need_no_third(monkeypatch):
    """Round-8 precheck 4: one read put the 6 under the neighbouring letter, another gave a digit to a thing that is none."""
    from oeh_policy.perception import digit_read
    shapes = {l: {'pos': [0.1 * k, -0.1]} for k, l in enumerate('ABCDE')}
    replies = iter(['{"A": 5, "B": 3, "D": 6}', '{"A": 5, "B": 3, "C": 6, "E": 4}', '{"A": 5, "B": 3, "C": 6}'])
    calls = []

    def ask(path, account, seconds=0):
        calls.append(account)
        return {'text': next(replies), 'usage': {'input_tokens': 100}, 'wall_s': 1.0, 'rc': 0, 'err': ''}

    monkeypatch.setattr(digit_read, 'ask', ask)
    reading = digit_read.read(shapes, '/tmp/x.png', ('review-6',), 0.765)
    assert {i['letter']: i['value'] for i in reading['items']} == {'A': 5, 'B': 3, 'C': 6} and len(calls) == 3  # D once and E once: not taken
    assert reading['judge']['usage'] == {'input_tokens': 300} and reading['note'] == '3 of 5 lettered shapes read as digits (3 reads)'
    replies = iter(['{"A": 5, "C": 6}', '{"A": 5, "C": 6}', '{"A": 1}'])
    calls.clear()
    reading = digit_read.read(shapes, '/tmp/x.png', ('review-6',), 0.765)
    assert {i['letter']: i['value'] for i in reading['items']} == {'A': 5, 'C': 6} and len(calls) == 2


def test_the_service_letters_every_digit_shape_on_the_head_image_and_the_read_gives_each_value_its_place(glyphs, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from oeh_policy.perception import arrange_locate_service as svc
    from oeh_policy.perception import digit_read
    from oeh_policy.perception import locate_service as core
    image, masks = scene(glyphs)
    episodes = core.Episodes(al.ArrangeLocator)
    episodes.of("ep").observe(0, HOME, Source(image, masks))  # the attempt's first look, as the row-0 prime does
    import threading
    server = SimpleNamespace(episodes=episodes, segmenter=None, shared=None, read_dir=str(tmp_path), read_accounts=("review-9",), one_at_a_time=threading.Lock())
    observation = {"vision": {cam: {"color": image if cam == "cam_head" else image * 0} for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
                   "state": {k: np.asarray(v, dtype=float) for k, v in HOME.items()}}
    params = {"attempt": "ep", "t": 3, "label": svc.VALUES_LABEL, "cameras": None, "near": None, "crops": False, "judge": True}
    core.validate_request(params)
    shapes, path, detail = svc.letter_shapes(server, params, observation)
    assert sorted(shapes) == ["A", "B", "C", "D"] and detail["shapes"] == {l: s["pos"] for l, s in shapes.items()}
    truth = {}
    for value, x, y, deg, up in DIGITS:
        letter = min(shapes, key=lambda l: math.dist(shapes[l]["pos"], (x, y)))
        assert math.dist(shapes[letter]["pos"], (x, y)) < 0.008
        truth[letter] = value
    assert [shapes[l]["px"][0] for l in "ABCD"] == sorted(s["px"][0] for s in shapes.values())  # lettered left to right in the image
    marked = cv2.imread(path)
    side = 2 * digit_read.TILE_HALF_PX * digit_read.TILE_UP  # the 2x image, and under it one row of four tiles
    assert marked.shape[1] == 2 * geo.SHAPE[1] and marked.shape[0] > 2 * geo.SHAPE[0] + side and path.endswith("ep_3-values.png")
    first = marked[2 * geo.SHAPE[0]:, :][10 + side // 2, 10 + side // 2 + (marked.shape[1] - 4 * side) // 5 - 10]
    assert tuple(int(v) for v in first) == tuple(reversed(DIGIT))  # the first tile's middle is the digit under letter A (BGR)
    monkeypatch.setattr(digit_read, "ask", lambda image_path, account, seconds=0: {"text": str(truth).replace("'", '"'), "usage": {"input_tokens": 1}, "wall_s": 1.0, "rc": 0, "err": ""})
    reading = digit_read.read(shapes, path, server.read_accounts, geo.TABLE_Z)
    assert {i["value"]: i["letter"] for i in reading["items"]} == {v: l for l, v in truth.items()}
    assert reading["judge"]["account"] == "review-9" and reading["judge"]["error"] is None and reading["note"] == "4 of 4 lettered shapes read as digits (2 reads)"


def test_the_pad_row_is_read_from_the_layout_rule_on_a_table_the_pads_barely_stand_out_from(glyphs):
    """Round 8, the first-look sweep: on 4 of 64 never-run layouts no pad was found (a patterned table of the pads' colour), on 1 a wrong row."""
    rng = np.random.RandomState(3)
    for count, y in ((4, -0.0975), (5, -0.062)):
        view, whole = geo.head_view(), (0, geo.SHAPE[0], 0, geo.SHAPE[1])
        image = (np.array(TABLE, float) + rng.normal(0.0, 14.0, geo.SHAPE + (1,))).clip(0, 255).astype(np.uint8)  # a rough table
        for k in range(count):
            m = shape._cover(view, disc(), ((k - (count - 1) / 2.0) * al.PAD_GAP_M, y, 0.0), (geo.TABLE_Z, geo.TABLE_Z + 0.005), whole, 2) > 0.5
            image[m] = np.array(TABLE, np.uint8) + np.array([6, 4, 3], np.uint8)  # smooth, and only a little off the table's colour
        row = al.pad_row_by_layout(view, image)
        assert row is not None and row["count"] == count and abs(row["y"] - y) <= 0.004, (count, y, row)
    assert al.pad_row_by_layout(geo.head_view(), np.zeros(geo.SHAPE + (3,), np.uint8) + np.array(TABLE, np.uint8)) is None  # a bare table: no row


def test_the_layout_row_stands_in_when_the_discs_give_none_or_another_row_and_is_not_used_when_they_agree(glyphs):
    image, masks = scene(glyphs)
    agreed = al.ArrangeLocator()
    agreed.observe(0, HOME, Source(image, masks))
    pads = agreed.locate("pads")["items"]
    assert agreed.layout_row["count"] == 4 and abs(agreed.layout_row["y"] - PADS[0][1]) <= 0.004 and agreed.detail["row_by"] == "discs"
    assert all(abs(p["pos"][0] - x) < 0.003 and abs(p["pos"][1] - y) < 0.003 for p, (x, y) in zip(pads, PADS))
    none = al.ArrangeLocator()  # SAM3 answers no pad prompt: no pad colour, no first-look disc
    none.observe(0, HOME, Source(image, {"digit": masks["digit"], "pad": []}))
    pads = none.locate("pads")["items"]
    assert none.detail["row_by"] == "layout" and len(pads) == 4
    assert all(abs(p["pos"][0] - x) < 1e-6 and abs(p["pos"][1] - y) <= 0.004 for p, (x, y) in zip(pads, PADS))
    wrong = al.ArrangeLocator()  # the discs' row fixed 6 cm off (round 8 sweep, random g1 l4: read at y -0.0065, truly -0.083)
    wrong.observe(0, HOME, Source(image, masks))
    wrong.first_pads, wrong.reader.pad_model = [dict(f, y=f["y"] + 0.06) for f in wrong.first_pads], None
    pads = wrong.locate("pads")["items"]
    assert wrong.detail["row_by"] == "layout" and all(abs(p["pos"][1] - PADS[0][1]) <= 0.004 for p in pads)


def test_a_digit_coloured_thing_off_the_table_area_where_digits_lie_is_not_lettered(glyphs):
    from oeh_policy.perception import digit_read
    image, masks = scene(glyphs, DIGITS + [(4, 0.30, 0.20, 10.0, True)])  # one more digit-coloured shape far behind the pads, as a distractor
    locator = al.ArrangeLocator()
    locator.observe(0, HOME, Source(image, masks))
    shapes, _ = digit_read.lettered(locator, image)
    assert len(shapes) == len(DIGITS) and all(s["pos"][1] <= digit_read.ZONE_Y_M[1] for s in shapes.values()), shapes
