"""fasten_screws round 2: the wrist-camera nut-over-bolt reading (fasten_wrist) on frames drawn with its own camera model, and the
trial skill nut_seat_obs driven against a kinematic stand-in for the trial api (the wrist frame is drawn from the stand-in's state, so
the skill's readings and moves close the loop the way they will in the simulator)."""
import json
import hashlib
import math
import os
import pathlib
import unittest

import numpy as np

from oeh_policy import rescue_fasten
from oeh_policy.perception import fasten_wrist as fw

REPO = pathlib.Path(__file__).resolve().parents[3]
LIBRARY = REPO / "experiments" / "precision" / "fasten_screws" / "skills"
RGB = {"red": (230, 20, 20), "blue": (20, 20, 230), "pink": (235, 150, 235), "yellow": (235, 205, 20), "white": (225, 225, 225)}
WOOD = (150, 95, 60)


def quat_down(yaw_deg):
    """Link pose with the tool x pointing straight down and the fingers' closing axis (link y) at ``yaw_deg`` in the world."""
    y = math.radians(yaw_deg)
    ly = np.array([math.cos(y), math.sin(y), 0.0])
    lx = np.array([0.0, 0.0, -1.0])
    lz = np.cross(lx, ly)
    m = np.stack([lx, ly, lz], 1)
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    x = math.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2
    return np.array([(m[2, 1] - m[1, 2]) / (4 * x), x, (m[0, 1] + m[1, 0]) / (4 * x), (m[0, 2] + m[2, 0]) / (4 * x)])


def frame(pos, quat, nut_in_hand, bolt_xy, colour):
    img = np.zeros((fw.HEIGHT, fw.WIDTH, 3), np.uint8)
    img[...] = WOOD
    img[fw.render(pos, quat, nut_in_hand, bolt_xy) > 0] = RGB[colour]
    return img


def hand_over(bolt_xy, nut_in_hand, offset, nut_dz, yaw_deg):
    """The link pose that holds the nut ``offset`` (world xy) off the bolt, its origin ``nut_dz`` over the bolt's base."""
    quat = quat_down(yaw_deg)
    nut = np.array([bolt_xy[0] + offset[0], bolt_xy[1] + offset[1], fw.TABLE_Z + nut_dz])
    return nut - fw._rot(quat) @ np.asarray(nut_in_hand), quat


class ReadTest(unittest.TestCase):
    def test_camera_model_is_the_configured_one(self):
        self.assertAlmostEqual(fw.FOCAL_PX, 397.04, places=1)
        uv, depth = fw.project([[0.1505, 0.0, 0.0]])        # the held nut's centre: below the image centre, on the middle column
        self.assertAlmostEqual(uv[0][0], 320.0, places=3)
        self.assertTrue(250 < uv[0][1] < 330 and 0.06 < depth[0] < 0.09)

    def test_reads_the_offset_for_every_colour_and_both_rest_yaws(self):
        bolt = np.array([-0.25, -0.17])
        cases = [("red", 150.0, (0.004, 0.007), (0.1512, 0.0, 0.006), 0.118), ("blue", 210.0, (-0.006, 0.003), (0.1498, 0.0, -0.004), 0.125),
                 ("pink", 210.0, (0.009, -0.004), (0.150, 0.0, 0.009), 0.090), ("yellow", 150.0, (0.0, 0.012), (0.152, 0.0, 0.0), 0.110),
                 ("white", 150.0, (-0.003, 0.002), (0.1505, 0.0, 0.002), 0.127)]
        for colour, yaw, offset, in_hand, dz in cases:
            pos, quat = hand_over(bolt, in_hand, offset, dz, yaw)
            out = fw.read(frame(pos, quat, in_hand, bolt, colour), colour, pos, quat, bolt + np.array([0.006, -0.005]))
            self.assertTrue(out["ok"], (colour, out))
            np.testing.assert_allclose(out["offset"], offset, atol=0.0006, err_msg=colour)
            np.testing.assert_allclose(out["bolt_xy"], bolt, atol=0.0006, err_msg=colour)
            np.testing.assert_allclose(out["nut_in_hand"], in_hand, atol=0.0008, err_msg=colour)

    def test_reads_without_a_prior(self):
        bolt = np.array([0.27, -0.19])
        pos, quat = hand_over(bolt, (0.1505, 0.0, 0.003), (0.011, 0.009), 0.12, 210.0)
        out = fw.read(frame(pos, quat, (0.1505, 0.0, 0.003), bolt, "blue"), "blue", pos, quat)
        self.assertTrue(out["ok"])
        np.testing.assert_allclose(out["offset"], (0.011, 0.009), atol=0.0008)

    def test_a_bolt_hidden_under_the_nut_is_not_ok(self):
        bolt = np.array([0.27, -0.19])
        quat = quat_down(210.0)
        away = -0.026 * (fw._rot(quat)[:2, 2])              # the bolt 26 mm toward the camera's side of the nut, low: behind the nut
        pos, quat = hand_over(bolt, (0.1505, 0.0, 0.0), -away, 0.068, 210.0)
        out = fw.read(frame(pos, quat, (0.1505, 0.0, 0.0), bolt, "red"), "red", pos, quat, bolt)
        self.assertFalse(out["ok"])

    def test_unknown_colour_is_refused(self):
        with self.assertRaises(ValueError):
            fw.read(np.zeros((480, 640, 3), np.uint8), "green", [0, 0, 1], [1, 0, 0, 0])


class LocatorSeatTest(unittest.TestCase):
    def test_seat_label_reads_the_wrist_frame_of_the_named_arm(self):
        from oeh_policy.perception import fasten_locate

        class Source:
            def __init__(self, images):
                self.images = images

            def image(self, cam):
                return self.images.get(cam)

        bolt = np.array([0.27, -0.19])
        pos, quat = hand_over(bolt, (0.1505, 0.0, 0.004), (0.007, -0.005), 0.12, 210.0)
        loc = fasten_locate.FastenLocator()
        loc.observe(40, {"right_ee_pose": np.r_[pos, quat], "left_ee_pose": np.zeros(7)},
                    Source({"cam_right_wrist": frame(pos, quat, (0.1505, 0.0, 0.004), bolt, "white"), "cam_head": np.zeros((480, 640, 3), np.uint8)}))
        reading = loc.locate("seat_white", cameras=["cam_right_wrist"])
        self.assertTrue(reading["seat"]["ok"])
        np.testing.assert_allclose(reading["seat"]["offset"], (0.007, -0.005), atol=0.0008)
        np.testing.assert_allclose(reading["pos"], [bolt[0], bolt[1], fw.TABLE_Z + fw.BOLT_H], atol=0.0008)
        self.assertEqual(reading["seat"]["arm"], "right")
        self.assertIsNone(loc.locate("seat_white", cameras=["cam_head"]))       # not a wrist camera
        self.assertIsNone(loc.locate("seat_white", cameras=["cam_left_wrist"]))  # no frame from that arm
        from oeh_policy import rescue_locate
        self.assertIn("seat", rescue_locate.READING_MORE)


class _Env:
    def __init__(self, api):
        self.api = api

    def get_obs(self):
        a = self.api
        return {"vision": {f"cam_{a.arm}_wrist": {"color": frame(a.pos, a.quat, a.in_hand, a.bolt, a.colour)}}}


class StandIn:
    """A kinematic trial api: the hand goes where it is told (plus a fixed tracking error), rows are counted with the trial's limits."""

    def __init__(self, arm, colour, bolt, in_hand, offset, nut_dz, yaw, error=(0.0004, -0.0003)):
        self.arm, self.colour, self.bolt, self.in_hand = arm, colour, np.asarray(bolt, float), in_hand
        self.pos, self.quat = hand_over(bolt, in_hand, offset, nut_dz, yaw)
        self.ledger = {"left": 1.0, "right": 1.0}
        self.ledger[arm] = 0.3125
        self.rows, self.error, self.env, self.trace = 0, np.array([error[0], error[1], 0.0]), _Env(self), []

    def state(self):
        return {"eef": {self.arm: {"position": self.pos.tolist(), "quaternion_wxyz": self.quat.tolist(), "gripper_command": self.ledger[self.arm]}}}

    def truth(self):
        return None

    def hold(self, steps=1, gripper=None, arm=None):
        assert 1 <= steps <= 5, steps
        self.rows += steps
        if gripper in ("open", "closed"):
            self.ledger[arm] = 1.0 if gripper == "open" else 0.0

    def open_gradually(self, arm, steps=14):
        self.rows += steps
        self.ledger[arm] = 1.0

    def move_to(self, arm, position, quaternion_wxyz, gripper="keep", tolerance_m=0.004, max_primitives=12):
        position, q = np.asarray(position, float), np.asarray(quaternion_wxyz, float)
        dist = float(np.linalg.norm(position - self.pos))
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(q / np.linalg.norm(q), self.quat)))))
        self.rows += max(1, math.ceil(dist / 0.02), math.ceil(ang / 0.1))
        moved = dist > 1e-9
        self.pos, self.quat = position + (self.error if moved else 0.0), q / np.linalg.norm(q)
        if gripper == "open":
            self.ledger[arm] = 1.0
        self.trace.append((self.rows, self.nut_offset(), self.nut_dz(), self.yaw(), self.ledger[arm]))
        return (float(np.linalg.norm(self.error)), 0.0)

    def nut(self):
        return self.pos + fw._rot(self.quat) @ np.asarray(self.in_hand)

    def nut_offset(self):
        return self.nut()[:2] - self.bolt

    def nut_dz(self):
        return float(self.nut()[2] - fw.TABLE_Z)

    def yaw(self):
        r = fw._rot(self.quat)
        return math.degrees(math.atan2(r[1, 1], r[0, 1])) % 360.0


def load_skill():
    os.environ["SKILL_LIBRARY"] = str(LIBRARY)
    space = {"np": np, "math": math}
    exec(compile((LIBRARY / "skills" / "nut_seat_obs.py").read_text(), "nut_seat_obs.py", "exec"), space)
    return space


class SeatSkillTest(unittest.TestCase):
    def test_library_record_matches_the_file(self):
        lib = json.loads((LIBRARY / "skills.json").read_text())
        rec = next(r for r in lib["skills"] if r["id"] == "nut_seat_obs")
        self.assertEqual(rec["code_sha256"], hashlib.sha256((LIBRARY / "skills" / "nut_seat_obs.py").read_bytes()).hexdigest())
        self.assertEqual([p["name"] for p in rec["parameters"]], ["arm", "colour", "nut", "mode", "along_mm", "across_mm", "strokes"])

    def test_screw_winds_aligns_touches_and_turns_about_the_bolt(self):
        skill = load_skill()
        api = StandIn("left", "red", (-0.25, -0.17), (0.151, 0.0, 0.007), (0.006, 0.008), 0.125, 150.0)
        out = skill["run"](api, None, "left", "red", "nut1", "screw", "0", "0", "3")
        self.assertEqual(out["status"], "done", out)
        events = [e["event"] for e in out["log"]]
        self.assertEqual(events.count("turned"), 3)
        self.assertEqual(events.count("regripped"), 2)
        wound = next(e for e in out["log"] if e["event"] == "wound")
        self.assertAlmostEqual(wound["yaw"], 210.0, delta=1.0)           # rest 150 + 60
        # from the touch on, the nut's axis stays on the bolt's (within the arm's own error) through every turn
        touch = next(i for i, t in enumerate(api.trace) if t[2] < 0.0612)
        for rows, offset, dz, yaw, grip in api.trace[touch:-1]:
            self.assertLess(float(np.linalg.norm(offset)), 0.0025, (rows, offset))
        yaws = [round(t[3]) for t in api.trace[touch:-1]]
        self.assertEqual(min(yaws), 90)                                  # 210 - 120
        self.assertEqual(max(yaws), 210)
        self.assertAlmostEqual(api.trace[touch][2], 0.0608 - rescue_fasten.SEAT_PRESS_M, delta=0.0012)
        self.assertEqual(api.ledger["left"], 1.0)
        self.assertLess(api.rows, 250)

    def test_screw_on_the_right_arm_uses_its_own_rest_yaw(self):
        skill = load_skill()
        api = StandIn("right", "white", (0.27, -0.19), (0.150, 0.0, -0.005), (-0.009, 0.004), 0.12, 210.0)
        out = skill["run"](api, None, "right", "white", "nut0", "screw", "0", "0", "2")
        self.assertEqual(out["status"], "done", out)
        self.assertAlmostEqual(next(e for e in out["log"] if e["event"] == "wound")["yaw"], 270.0, delta=1.0)

    def test_drop_puts_the_nut_at_the_chosen_offset_and_goes_past_contact(self):
        skill = load_skill()
        api = StandIn("right", "blue", (0.27, -0.19), (0.1505, 0.0, 0.004), (0.010, -0.006), 0.125, 210.0)
        out = skill["run"](api, None, "right", "blue", "nut0", "drop", "0", "4.5", "0")
        self.assertEqual(out["status"], "done", out)
        fz = fw._rot(quat_down(210.0))[:2, 2]
        arrived = next(t for t in api.trace if t[2] < 0.0608 - 0.004)    # the first point past contact: the overtravel (the press comes later)
        np.testing.assert_allclose(arrived[1], 0.0045 * fz, atol=0.0015)
        self.assertAlmostEqual(arrived[2], 0.0608 - rescue_fasten.SEAT_OVERTRAVEL_M, delta=0.0012)
        self.assertLess(api.rows, 120)

    def test_no_reading_is_reported_not_guessed(self):
        skill = load_skill()
        api = StandIn("left", "red", (-0.25, -0.17), (0.151, 0.0, 0.0), (0.2, 0.2), 0.125, 150.0)   # the bolt is nowhere near
        out = skill["run"](api, None, "left", "red", "nut1", "screw", "0", "0", "3")
        self.assertEqual(out["status"], "no_wrist_reading")


class _OnlineApi:
    """The rescue api as nut_seat_obs uses it, kinematic; api.locate goes through the real FastenLocator on a frame drawn from the state."""

    def __init__(self, arm, colour, bolt, in_hand, offset, nut_dz, yaw, grip=0.3125):
        from oeh_policy.perception import fasten_locate
        self.arm, self.colour, self.bolt, self.in_hand = arm, colour, np.asarray(bolt, float), in_hand
        self.pos, self.quat = hand_over(bolt, in_hand, offset, nut_dz, yaw)
        self.grip, self.rows, self.locator, self.trace, self.labels = grip, 0, fasten_locate.FastenLocator(), [], []
        self._skill_used = self._skill_primitives = 0
        self._skill_budget = None
        self.limits = {"correction_max_translation_m": 0.05, "correction_max_rotation_rad": 0.35, "row_max_translation_m": 0.02, "row_max_rotation_rad": 0.1}

    def _state(self):
        return {"remaining_rows": 400, "eef": {self.arm: {"position": self.pos.tolist(), "quaternion_wxyz": self.quat.tolist(), "gripper_command": self.grip}}}

    def _spend(self, steps):
        from oeh_policy import rescue_skills
        if self._skill_budget is not None and self._skill_used + steps > self._skill_budget:
            raise rescue_skills.BudgetExhausted("rows")
        self._skill_used += steps

    def _eef(self, arm, position, quaternion, gripper, steps):
        position, q = np.asarray(position, float), np.asarray(quaternion, float)
        dist = float(np.linalg.norm(position - self.pos))
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(q, self.quat)))))
        assert dist <= 0.05 + 1e-6 and ang <= 0.35 + 1e-6, (dist, ang)                 # the correction limits of one primitive
        assert dist / steps <= 0.02 + 1e-6 and ang / steps <= 0.1 + 1e-6, (dist, ang, steps)  # and of one row
        self._spend(steps)
        self._skill_primitives += 1
        self.pos, self.quat = position + np.array([0.0004, -0.0003, 0.0]), q
        if gripper == "open":
            self.grip = 1.0
        nut = self.pos + fw._rot(self.quat) @ np.asarray(self.in_hand)
        self.trace.append((nut[:2] - self.bolt, float(nut[2] - fw.TABLE_Z), self.grip))
        return {"executed_rows": steps}

    def _hold(self, steps=1, gripper=None, arm=None):
        assert 1 <= steps <= 5, steps                                                  # correction_max_steps
        assert gripper in (None, "keep", "open", "closed"), gripper
        self._spend(steps)
        if gripper in ("open", "closed"):
            assert arm == self.arm, arm
            self.grip = 1.0 if gripper == "open" else 0.0                              # the cell's gripper has two commands
        return {"executed_rows": steps}

    def _set_opening(self, arm, command, steps=2):
        # the cell's rule (review_rescue_cell._skill_motion): an opening command only tightens a grip that is already held
        if self.grip > 0.75 or not 0 <= command <= 1:
            raise ValueError(f"an opening command tightens a grip: in 0..1, on a current {self.grip} of at most 0.75")
        assert command < self.grip, (command, self.grip)
        self._spend(steps)
        self.grip = float(command)
        return {"executed_rows": steps}

    def locate(self, label, cameras=None, near=None, crops=False):
        self.labels.append((label, tuple(cameras or ())))

        class Source:
            def __init__(s, images):
                s.images = images

            def image(s, cam):
                return s.images.get(cam)

        self.locator.observe(self._skill_used, {f"{self.arm}_ee_pose": np.r_[self.pos, self.quat]},
                             Source({f"cam_{self.arm}_wrist": frame(self.pos, self.quat, self.in_hand, self.bolt, self.colour), "cam_head": np.zeros((480, 640, 3), np.uint8)}))
        return self.locator.locate(label, cameras=cameras, near=near)


class OnlinePrimitiveTest(unittest.TestCase):
    def test_nut_seat_obs_reads_the_wrist_and_screws_within_the_limits(self):
        api = _OnlineApi("left", "white", (-0.25, -0.17), (0.151, 0.0, 0.007), (0.008, -0.006), 0.125, 150.0)
        out = rescue_fasten.nut_seat_obs(api, "left", "white")
        self.assertEqual(out["status"], "done", out)
        self.assertEqual(out["mode"], rescue_fasten.SEAT_MODE)
        self.assertEqual(set(api.labels), {("seat_white", ("cam_left_wrist",))})
        self.assertEqual([e["event"] for e in out["log"]].count("turned"), rescue_fasten.SEAT_STROKES)
        low = [t for t in api.trace if t[1] < 0.0612]
        # mode hook: through the strokes the nut stays SEAT_HOOK_ACROSS_M off the bolt's axis (this stand-in has no contact)
        for t in low[:-1]:
            self.assertAlmostEqual(float(np.linalg.norm(t[0])), rescue_fasten.SEAT_HOOK_ACROSS_M, delta=0.0025)
        self.assertGreater(min(t[1] for t in api.trace), 0.0608 - 0.002)              # and the hand never drives it into the tip
        self.assertEqual(api.grip, 1.0)
        self.assertLessEqual({t[2] for t in api.trace}, {0.3125, 0.0, 1.0})          # after the first let-go: closed or open, nothing between
        self.assertIn(0.0, {t[2] for t in api.trace})
        self.assertLessEqual(out["rows"], rescue_fasten.SEAT_ROWS)
        self.assertEqual(api._skill_budget, None)

    def test_nut_seat_obs_refuses_an_open_hand_and_reports_a_hidden_bolt(self):
        api = _OnlineApi("right", "red", (0.27, -0.19), (0.1505, 0.0, 0.0), (0.0, 0.0), 0.125, 210.0, grip=1.0)
        self.assertEqual(rescue_fasten.nut_seat_obs(api, "right", "red")["status"], "not_holding")
        api = _OnlineApi("right", "red", (0.27, -0.19), (0.1505, 0.0, 0.0), (0.2, 0.2), 0.125, 210.0)
        out = rescue_fasten.nut_seat_obs(api, "right", "red")
        self.assertEqual(out["status"], "no_wrist_reading")
        self.assertLessEqual(out["rows"], 4)                                         # it read and gave the hand back: no motion

    def test_registered_as_an_observed_only_primitive(self):
        from oeh_policy import rescue_skills
        review = {"rescue_cell": True, "guard": {"hold_grip": True, "even_eef": True}, "takeover_program": {"advisory": True, "observed_only": True}}
        value = {"enabled": True, "primitives": ["locate", "nut_seat_obs"], "truth_in_cell": False, "model_cells": True,
                 "locate": {"provider": "perception", "socket": "/tmp/x.sock"}}
        out = rescue_skills.validate_rescue_skills(value, review)
        self.assertIn("nut_seat_obs", out["primitives"])
        self.assertIn("nut_seat_obs", rescue_skills.READ_NO_TRUTH)
        self.assertEqual(rescue_skills.SKILL_ROWS["nut_seat_obs"], rescue_fasten.SEAT_ROWS)
        self.assertIn("api.nut_seat_obs(arm, colour)", rescue_skills.tool_text({"review": {"rescue_skills": out}}))


if __name__ == "__main__":
    unittest.main()
