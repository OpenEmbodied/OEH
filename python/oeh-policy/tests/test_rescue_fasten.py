"""fasten_screws round 1: the head-camera locator, the nut_place_obs primitive against a scripted api, and its registration."""
import math
import pathlib
import unittest

import numpy as np

from oeh_policy import rescue_fasten, rescue_skills
from oeh_policy.perception import fasten_locate


def scene(parts):
    """An RGB head frame: wood plus colour squares; parts = [(colour, cx, cy, size)]."""
    img = np.zeros((480, 640, 3), np.uint8)
    img[...] = (150, 90, 50)  # a brown table
    rgb = {"red": (255, 20, 20), "blue": (20, 20, 255), "pink": (235, 160, 235), "yellow": (240, 220, 20)}
    for colour, cx, cy, size in parts:
        img[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2] = rgb[colour]
    return img


class _Source:
    def __init__(self, img):
        self.img = img

    def image(self, cam):
        return self.img if cam == "cam_head" else None


class LocatorTest(unittest.TestCase):
    def test_the_larger_blob_is_the_bolt_and_it_is_kept(self):
        loc = fasten_locate.FastenLocator()
        first = scene([("red", 200, 280, 22), ("red", 300, 300, 14), ("blue", 400, 250, 20), ("blue", 150, 320, 12)])
        loc.observe(0, {"left_ee_pose": np.zeros(7)}, _Source(first))
        bolt = loc.locate("bolt_red")
        np.testing.assert_allclose(bolt["px"], [200, 280], atol=1.5)
        self.assertEqual(bolt["pos"], fasten_locate.to_table(bolt["px"]) + [fasten_locate.BOLT_TOP_Z])
        nut = loc.locate("nut_red")
        np.testing.assert_allclose(nut["px"], [300, 300], atol=1.5)
        # later the nut is lifted and reads larger and higher; the kept bolt reading stands
        later = scene([("red", 200, 280, 22), ("red", 205, 240, 40)])
        loc.observe(50, {"left_ee_pose": np.zeros(7)}, _Source(later))
        np.testing.assert_allclose(loc.locate("bolt_red")["px"], [200, 280], atol=1.5)
        np.testing.assert_allclose(loc.locate("nut_red")["px"], [205, 240], atol=1.5)
        self.assertIsNone(loc.locate("bolt_green"))
        self.assertIsNone(loc.locate("bolt_yellow"))

    def test_homography_maps_the_calibration_frame_centre_onto_the_table(self):
        x, y = fasten_locate.to_table([320, 280])
        self.assertTrue(-0.5 < x < 0.5 and -0.4 < y < 0.1, (x, y))


class _Api:
    """A scripted rescue api: the arm follows eef targets until the nut meets the bolt tip; the gripper opens on command."""

    def __init__(self, bolt_xy, nut_offset_m, bolt_reading=None, nut_low_m=0.0, start_z=1.03):
        self.bolt = np.array(bolt_xy)
        self.pos = np.array([bolt_xy[0] - nut_offset_m[0], bolt_xy[1] - nut_offset_m[1], start_z])
        self.nut_low_m = nut_low_m  # the held nut sits this much lower in the hand than NUT_IN_HAND says
        # tool x points down: the nut is 150.4 mm below the link; the link's xy is the nut's xy
        self.quat = np.array([0.5, -0.5, 0.5, 0.5])  # x -> -z
        self.grip = 0.5
        self._skill_used = self._skill_primitives = 0
        self._skill_budget = None
        self.limits = {"correction_max_translation_m": 0.05, "correction_max_rotation_rad": 0.35, "row_max_translation_m": 0.02}
        self.bolt_reading = {"pos": [bolt_xy[0], bolt_xy[1], 0.8175], "confidence": 0.9, "note": "test"} if bolt_reading is None else bolt_reading
        self.calls = []
        self.commanded_z = []
        self.holding = True
        self.press_floor_link_z = None
        self.eef_log = []

    def _state(self):
        return {"remaining_rows": 400, "eef": {"left": {"position": self.pos.tolist(), "quaternion_wxyz": self.quat.tolist(), "gripper_command": self.grip},
                                               "right": {"position": [0.3, -0.35, 0.92], "quaternion_wxyz": [0.707, 0, 0, 0.707], "gripper_command": 1.0}}}

    def _spend(self, steps):
        if self._skill_budget is not None and self._skill_used + steps > self._skill_budget:
            raise rescue_skills.BudgetExhausted("rows")

    def _eef(self, arm, position, quaternion, gripper, steps):
        self._spend(steps)
        target = np.asarray(position, dtype=float)
        nut_xy = target[:2]
        d = float(np.linalg.norm(nut_xy - self.bolt))
        # a level nut on the tip has its origin 60.8 mm over the bolt base (0.765); the hand cannot go lower while it holds the nut
        tip_link_z = (0.765 + 0.0608 if d < 0.012 else 0.7736) + 0.1504 + self.nut_low_m
        self.commanded_z.append(float(target[2]))
        if self.grip >= 0.999:
            self.holding = False  # let go: the hand no longer carries the nut
        if self.holding and self.grip <= 0.75:
            target[2] = max(target[2], tip_link_z)
        elif not self.holding and self.press_floor_link_z is not None and self.grip <= 0.75:
            target[2] = max(target[2], self.press_floor_link_z)  # a seated nut under the half-closed fingers
        self.eef_log.append((float(target[0]), float(target[1]), float(target[2]), self.grip, self.holding))
        self.pos = target
        self._skill_used += steps; self._skill_primitives += 1
        self.calls.append(("eef", round(d * 1000, 1)))
        return {"executed_rows": steps}

    def _hold(self, steps=1, gripper=None, arm=None):
        self._spend(steps); self._skill_used += steps
        return {"executed_rows": steps}

    def _set_opening(self, arm, command, steps=2):
        self._spend(steps); self._skill_used += steps; self.grip = float(command)
        self.calls.append(("open", round(command, 2)))
        return {"executed_rows": steps}

    def locate(self, label, **kw):
        self.calls.append(("locate", label))
        return self.bolt_reading


class PrimitiveTest(unittest.TestCase):
    def test_stop_height_comes_from_scene_constants_and_the_hand(self):
        # tool x straight down: the nut hangs 150.4 mm under the link, its bottom HOVER_CLEAR_M over a tip at 60.8 mm over z 0.765
        self.assertAlmostEqual(rescue_fasten.hover_link_z([0.5, -0.5, 0.5, 0.5]), 0.765 + 0.0608 + rescue_fasten.HOVER_CLEAR_M + 0.1504, places=4)
        self.assertTrue(0.002 <= rescue_fasten.HOVER_CLEAR_M <= 0.005)
        # pre-check state P-g2l1-150 (truth, offline): link z 1.047563, nut z 0.896435 -> the nut sits 151.1 mm under the link, so
        # at the stop the nut's real bottom gap is 2-5 mm (a level nut on the tip: origin 60.8 mm over the bolt base)
        q = [0.60962, -0.355268, 0.61621, 0.349904]
        z = rescue_fasten.hover_link_z(q)
        gap_mm = (z - (1.047563 - 0.896435) - 0.765 - 0.0608) * 1000
        self.assertTrue(2.0 <= gap_mm <= 5.0, gap_mm)

    def test_places_over_the_bolt_hovers_and_releases_without_pressing(self):
        api = _Api((0.1, -0.2), (0.012, -0.006))
        out = rescue_fasten.nut_place_obs(api, "left", "red")
        self.assertEqual(out["status"], "released", out)
        np.testing.assert_allclose(out["delta_mm"], [12.0, -6.0], atol=0.5)
        self.assertEqual(api.calls[0], ("locate", "bolt_red"))
        z_stop = rescue_fasten.hover_link_z(api.quat)
        self.assertEqual(out["stop_z"], round(z_stop, 4))
        self.assertEqual(out["hover"], "reached")
        self.assertAlmostEqual(out["est_clear_mm"], rescue_fasten.HOVER_CLEAR_M * 1000, delta=0.6)
        # never commanded under the stop height while holding: no press, no second descent
        self.assertGreaterEqual(min(e[2] for e in api.eef_log if e[4]), z_stop - 1e-6)  # while the nut is held
        opens = [c[1] for c in api.calls if c[0] == "open"]
        opens = opens[:opens.index(1.0) + 1]  # the release (the righting's close/open follow)
        self.assertEqual(len(opens), 7)
        self.assertEqual(opens[-1], 1.0)
        self.assertTrue(all(b > a for a, b in zip(opens, opens[1:])))
        # the release starts at the stop: every eef before the first open is at or over it, then only the lift
        first_open = next(i for i, c in enumerate(api.calls) if c[0] == "open")
        self.assertFalse(any(c[0] == "eef" for c in api.calls[first_open:first_open + 7]))
        self.assertLessEqual(out["rows"], 120)
        end_of_righting = 0.765 + rescue_fasten.RIGHT_START_DZ - rescue_fasten.RIGHT_PRESS_M + 0.1504
        self.assertAlmostEqual(api.pos[2], end_of_righting + rescue_fasten.LIFT_M, places=2)

    def test_a_nut_lower_in_the_hand_stops_the_hand_on_the_tip_and_is_released_there(self):
        api = _Api((0.1, -0.2), (0.004, 0.0), nut_low_m=0.008)
        out = rescue_fasten.nut_place_obs(api, "left", "blue")
        self.assertEqual(out["status"], "released", out)
        self.assertEqual(out["hover"], "blocked")
        # one blocked 3 mm step at most, then the release: never pressed further
        z_stop = rescue_fasten.hover_link_z(api.quat)
        self.assertGreaterEqual(min(e[2] for e in api.eef_log if e[4]), z_stop - 1e-6)  # while the nut is held
        self.assertEqual([c[1] for c in api.calls if c[0] == "open"].index(1.0), 6)  # the 7-command release

    def test_refuses_without_a_reading_or_a_grip_or_from_under_the_stop_height(self):
        api = _Api((0.1, -0.2), (0.0, 0.0), bolt_reading=None)
        api.bolt_reading = None
        self.assertEqual(rescue_fasten.nut_place_obs(api, "left", "red")["status"], "no_bolt_reading")
        api = _Api((0.1, -0.2), (0.0, 0.0)); api.grip = 1.0
        self.assertEqual(rescue_fasten.nut_place_obs(api, "left", "red")["status"], "not_holding")
        api = _Api((0.1, -0.2), (0.0, 0.0))
        self.assertEqual(rescue_fasten.nut_place_obs(api, "left", "green")["status"], "refused_colour")
        api = _Api((0.1, -0.2), (0.01, 0.0), start_z=0.97)
        out = rescue_fasten.nut_place_obs(api, "left", "red")
        self.assertEqual(out["status"], "below_stop_height")
        self.assertFalse(any(c[0] in ("eef", "open") for c in api.calls))


class RightingTest(unittest.TestCase):
    """After the release, before the lift: grip point over the bolt reading, open fingers down to RIGHT_START_DZ, close to
    RIGHT_GRIP, press RIGHT_PRESS_M, open, lift (OpenWAM's one recovery of a nut leaning on the tip, round-0 truth replay)."""

    def _grip_xy(self, api, x, y, z):
        return np.array([x, y, z]) + rescue_fasten._rot(api.quat) @ np.asarray(rescue_fasten.NUT_IN_HAND)

    def test_rights_after_the_release_over_the_bolt_reading(self):
        api = _Api((0.1, -0.2), (0.006, -0.004))
        out = rescue_fasten.nut_place_obs(api, "left", "red")
        self.assertEqual(out["status"], "released", out)
        r = out["righting"]
        self.assertEqual(r["how"], "reached")
        self.assertAlmostEqual(r["pressed_mm"], rescue_fasten.RIGHT_PRESS_M * 1000, delta=0.6)
        self.assertTrue(0.0045 <= rescue_fasten.RIGHT_PRESS_M <= 0.010)
        self.assertEqual(rescue_fasten.RIGHT_GRIP, 0.5)
        # the gripper: 7 rising commands to open (release), then down to 0.5 (close), then up to open again
        opens = [c[1] for c in api.calls if c[0] == "open"]
        i_open = opens.index(1.0)
        closing = opens[i_open + 1:opens.index(rescue_fasten.RIGHT_GRIP) + 1]
        self.assertTrue(len(closing) >= 2 and all(b < a for a, b in zip(closing, closing[1:])), opens)
        self.assertEqual(opens[-1], 1.0)
        # every half-closed eef is with the grip point over the bolt reading (within 1.5 mm) and between the start and the press depth
        start_z = 0.765 + rescue_fasten.RIGHT_START_DZ
        pressed = [e for e in api.eef_log if not e[4] and e[3] <= 0.75]
        self.assertTrue(pressed)
        for x, y, z, _, _ in pressed:
            g = self._grip_xy(api, x, y, z)
            self.assertLess(np.linalg.norm(g[:2] - api.bolt) * 1000, 1.5)
            self.assertGreaterEqual(g[2], start_z - rescue_fasten.RIGHT_PRESS_M - 1e-4)
            self.assertLessEqual(g[2], start_z + 0.002)
        # it ends lifted with the fingers open
        self.assertEqual(api.grip, 1.0)
        self.assertGreater(api.pos[2], 0.765 + rescue_fasten.RIGHT_START_DZ + 0.1504 + 0.04)
        self.assertLessEqual(out["rows"], 120)

    def test_a_seated_nut_stops_the_press_and_is_left_alone(self):
        api = _Api((0.1, -0.2), (0.004, 0.002))
        api.press_floor_link_z = 0.765 + rescue_fasten.RIGHT_START_DZ - 0.002 + 0.1504  # blocked 2 mm into the press
        out = rescue_fasten.nut_place_obs(api, "left", "blue")
        self.assertEqual(out["status"], "released", out)
        self.assertEqual(out["righting"]["how"], "blocked")
        self.assertLess(out["righting"]["pressed_mm"], 4.0)
        # after the block: no more downward commands with the fingers half-closed
        log = [e for e in api.eef_log if not e[4]]
        i_block = max(i for i, e in enumerate(log) if e[3] <= 0.75)
        self.assertEqual(api.grip, 1.0)
        self.assertTrue(all(e[2] >= log[i_block][2] - 1e-6 for e in log[i_block + 1:]))

    def test_the_hover_release_itself_is_unchanged(self):
        # the release half of the skill is pre-check 4's: nothing under the stop height before the fingers open
        api = _Api((0.1, -0.2), (0.012, -0.006))
        out = rescue_fasten.nut_place_obs(api, "left", "red")
        z_stop = rescue_fasten.hover_link_z(api.quat)
        holding = [e for e in api.eef_log if e[4]]
        self.assertGreaterEqual(min(e[2] for e in holding), z_stop - 1e-6)
        self.assertEqual(out["hover"], "reached")
        self.assertAlmostEqual(rescue_fasten.HOVER_CLEAR_M, 0.0045)


class LibraryCopyTest(unittest.TestCase):
    """The scripted pre-check runs the skill library's copy (experiments/precision/fasten_screws/skills/skills/nut_place_obs.py);
    its stop height must equal the online primitive's."""

    def test_library_copy_has_the_same_stop_height_and_no_press(self):
        path = pathlib.Path(__file__).resolve().parents[3] / "experiments/precision/fasten_screws/skills/skills/nut_place_obs.py"
        src = path.read_text()
        g = {"np": np, "math": math}
        exec(compile(src, str(path), "exec"), g)  # noqa: S102  (the library's own loader injects np/math the same way)
        for name in ("BOLT_BASE_Z", "NUT_ON_TIP_DZ", "HOVER_CLEAR_M", "APPROACH_M", "STEP_M", "RIGHT_START_DZ", "RIGHT_PRESS_M",
                     "RIGHT_GRIP", "RIGHT_CLOSE_ROWS", "RIGHT_OPEN_ROWS"):
            self.assertEqual(g[name], getattr(rescue_fasten, name), name)
        np.testing.assert_allclose(g["NUT_IN_HAND"], rescue_fasten.NUT_IN_HAND)
        for q in ([0.5, -0.5, 0.5, 0.5], [0.60962, -0.355268, 0.61621, 0.349904], [0.705705, -0.000305, -0.00111, 0.708505]):
            self.assertAlmostEqual(g["hover_link_z"](q), rescue_fasten.hover_link_z(q), places=9)
        for gone in ("_descend", "JIGGLE_M", "SEAT_DROP_M", "MAX_DESCENT_M"):
            self.assertNotIn(gone, g)


class RegistrationTest(unittest.TestCase):
    def test_nut_place_obs_runs_observed_only_with_the_perception_locate(self):
        review = {"rescue_cell": True, "guard": {"hold_grip": True, "even_eef": True}, "takeover_program": {"advisory": True, "observed_only": True}}
        value = {"enabled": True, "primitives": ["locate", "nut_place_obs"], "truth_in_cell": False, "model_cells": True,
                 "locate": {"provider": "perception", "socket": "/tmp/x.sock", "prime_label": "bolt_red"}}
        out = rescue_skills.validate_rescue_skills(value, review)
        self.assertIn("nut_place_obs", out["primitives"])
        self.assertIn("nut_place_obs", rescue_skills.READ_NO_TRUTH)
        self.assertEqual(rescue_skills.SKILL_ROWS["nut_place_obs"], rescue_fasten.SKILL_ROWS)
        with self.assertRaises(ValueError):
            rescue_skills.validate_rescue_skills({**value, "primitives": ["nut_place_obs"]}, review)
        self.assertIn("api.nut_place_obs(arm, colour)", rescue_skills.tool_text({"review": {"rescue_skills": out}}))


if __name__ == "__main__":
    unittest.main()
