"""ToastLocator on synthetic pictures drawn from the published outlines (perception/toast_assets.json) through the public cameras: the toaster's
silhouette, a slice standing in an opening, a slice in a closed hand turned on its pinch plane."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")  # the node's CPU test venv has no cv2, as test_hang_locate

from oeh_policy.perception import pose_geometry as geo
from oeh_policy.perception import toast_locate as tl

BREAD_RGB = (196, 150, 92)
TOASTER_RGB = (225, 225, 228)
TABLE_RGB = (90, 70, 60)
DARK_RGB = (20, 20, 22)
HOME = {'left_ee_pose': [-0.2995, -0.3523, 0.9215, 0.707, 0.0, 0.0, 0.7072], 'right_ee_pose': [0.3005, -0.3523, 0.9215, 0.7072, 0.0, 0.0, -0.707],
        'left_ee_joint_state': [1.0], 'right_ee_joint_state': [1.0]}


def _rv(axis, deg):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = math.radians(deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _poly(view, image, pts, colour):
    rows, cols, depth = view.project(np.asarray(pts))
    poly = np.stack([cols, rows], axis=1).astype(np.int32)
    cv2.fillConvexPoly(image, poly, colour)


def _rect(centre, a, b, w, h):
    return [centre + a * su * w / 2 + b * sv * h / 2 for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


class Source:
    def __init__(self, images, masks):
        self.images, self.found = images, masks

    def image(self, cam):
        return self.images.get(cam)

    def masks(self, name, cam):
        return self.found.get((name, cam), [])


def _scene(model='00000', pos=(0.20, -0.07), yaw=-90.0, slice_in=None, held=None):
    """The head picture: table, the toaster's hull with its openings dark, a slice standing in opening ``slice_in`` and one held at ``held``
    (tcp, hand rotation, in-hand tilt). Returns the image, the toaster mask, the slice masks, the state and the truth."""
    toasters, size = tl.load_assets()
    t = toasters[model]
    p = np.array([pos[0], pos[1], geo.TABLE_Z - t['z_min']])
    view = geo.head_view()
    image = np.zeros((*geo.SHAPE, 3), np.uint8)
    image[:] = TABLE_RGB
    full = (0, 0, *geo.SHAPE)
    toaster = tl.render(view, t['points'], geo.rz(yaw), p, full)
    image[toaster] = TOASTER_RGB
    slots = tl.slots_of(t, p, yaw)
    for s in slots:
        axis = np.array([*s['axis'], 0.0])
        across = np.cross([0, 0, 1.0], axis)
        top = s['centre'].copy()
        _poly(view, image, _rect(top, axis, across, s['length'], s['width']), DARK_RGB)
    masks = []
    state = {k: list(v) for k, v in HOME.items()}
    if slice_in is not None:
        s = next(s for s in slots if s['side'] == slice_in)
        axis = np.array([*s['axis'], 0.0])
        top = s['floor_z'] + size['h']
        above = max(top - s['rim_z'], 0.005)  # the toaster hides the rest: only what stands over the rim is drawn
        centre = np.array([s['centre'][0], s['centre'][1], s['rim_z'] + above / 2])
        img = np.zeros(geo.SHAPE, np.uint8)
        _poly(view, img, _rect(centre, axis, np.array([0, 0, 1.0]), size['w'], above), 1)
        visible = img.astype(bool)
        image[visible] = BREAD_RGB
        masks.append(visible)
    truth = {'pos': p, 'yaw': yaw, 'slots': slots}
    if held is not None:
        tcp, rot, tilt = held
        n = rot[:, 1]
        b = -rot[:, 0]
        a = np.cross(n, b)
        frame = _rv(n, tilt) @ np.column_stack([a, n, b])
        centre = tcp - frame[:, 2] * (size['h'] / 2 - 0.02)
        img = np.zeros(geo.SHAPE, np.uint8)
        _poly(view, img, _rect(centre, frame[:, 0], frame[:, 2], size['w'], size['h']), 1)
        mask = img.astype(bool)
        image[mask] = BREAD_RGB
        masks.append(mask)
        link = tcp - rot @ np.array(geo.TCP_OFFSET)
        state['right_ee_pose'] = [*link.tolist(), *geo.matrix_quat(rot)]
        state['right_ee_joint_state'] = [0.43]
        truth['held'] = {'frame': frame, 'centre': centre, 'bottom': min(float(c[2]) for c in _rect(centre, frame[:, 0], frame[:, 2], size['w'], size['h']))}
    sources = {('toaster', 'cam_head'): [(toaster, 0.9)], ('bread', 'cam_head'): [(m, 0.8) for m in masks]}
    return image, sources, state, truth


def _locator(image, sources, state):
    loc = tl.ToastLocator()
    loc.observe(0, state, Source({'cam_head': image}, sources))
    return loc


def test_the_assets_carry_two_openings_per_toaster_along_its_x():
    toasters, size = tl.load_assets()
    assert sorted(toasters) == ['00000', '00001', '00002', '00004']
    for t in toasters.values():
        assert len(t['slots']) == 2
        for s in t['slots']:
            assert s['rim_z'] - s['floor_z'] > 0.08
            assert size['w'] - 0.002 < s['length'] < size['w'] + 0.05
    assert size['thick'] == pytest.approx(0.0118, abs=0.0005)


@pytest.mark.parametrize('model,pos,yaw', [('00000', (0.20, -0.07), -90.0), ('00004', (0.12, -0.05), -100.0), ('00001', (0.28, -0.10), -80.0)])
def test_the_toaster_is_fitted_and_its_openings_named_by_side(model, pos, yaw):
    image, sources, state, truth = _scene(model, pos, yaw)
    reading = _locator(image, sources, state).locate('toaster')
    assert reading is not None and reading['confidence'] > 0.5
    assert math.dist(reading['pos'][:2], truth['pos'][:2]) < 0.01
    assert abs(geo.wrap(reading['yaw'][0]['deg'] - yaw)) <= 3
    slots = reading['toast']['slots']
    assert [s['side'] for s in slots] == ['right', 'left']
    assert slots[0]['centre'][0] > slots[1]['centre'][0]
    for got, want in zip(slots, truth['slots']):
        assert math.dist(got['centre'][:2], want['centre'][:2]) < 0.01


@pytest.mark.parametrize('side', ['right', 'left'])
def test_a_slice_standing_in_an_opening_is_read_there(side):
    # t1: a seated slice stands 2.3 cm over the rim
    image, sources, state, truth = _scene(model='00001', pos=(0.22, -0.07), slice_in=side)
    reading = _locator(image, sources, state).locate('toaster')
    by = {s['side']: s for s in reading['toast']['slots']}
    other = 'left' if side == 'right' else 'right'
    assert by[side]['occupied'] is True
    assert by[other]['occupied'] is False
    assert by[side]['top_seen_z'] <= by[side]['seat_top_z'] + tl.HIGH_M


@pytest.mark.parametrize('tilt,approach', [(0.0, 0.0), (15.0, 20.0), (-10.0, 25.0)])
def test_the_held_slice_is_read_on_its_pinch_plane(tilt, approach):
    down = np.column_stack([[0, 0, -1.0], [1.0, 0, 0], np.cross([0, 0, -1.0], [1.0, 0, 0])])  # pointing down, fingers along x
    rot = _rv(down[:, 1], approach) @ down
    tcp = np.array([0.22, -0.10, 1.05])
    image, sources, state, truth = _scene(held=(tcp, rot, tilt))
    reading = _locator(image, sources, state).locate('held_slice', near=tcp.tolist())
    assert reading is not None, 'no reading'
    t = reading['toast']
    assert t['arm'] == 'right'
    frame = truth['held']['frame']
    # the edge read nearer horizontal lies along one of the true edges within 2 degrees
    a = np.asarray(t['edge_a'])
    assert min(math.degrees(math.acos(min(1.0, abs(float(a @ frame[:, k]))))) for k in (0, 2)) < 2.0
    assert t['bottom_z'] == pytest.approx(truth['held']['bottom'], abs=0.006)
    assert math.dist(t['centre'], truth['held']['centre']) < 0.01
