"""fasten_screws round 2, the pick: fasten_wrist.read_table_nut and fasten_locate.table_parts on drawn frames, and the bodies
rescue_fasten.pick_nut / move_nut / seat_nut chained in a kinematic world (nuts on a table, two hands, frames drawn from the world's
state with the wrist camera's own model), so the readings and the moves close the loop the way they will in the simulator."""
import math
import unittest

import cv2
import numpy as np

from oeh_policy import rescue_fasten as rf
from oeh_policy.perception import fasten_locate, fasten_wrist as fw

RGB = {"red": (230, 20, 20), "blue": (20, 20, 230), "pink": (235, 150, 235), "yellow": (235, 205, 20), "white": (225, 225, 225)}
WOOD = (150, 95, 60)
HOME = {"left": (np.array([-0.3, -0.352, 0.922]), np.array([0.7071, 0.0, 0.0, 0.7071])),
        "right": (np.array([0.3, -0.352, 0.922]), np.array([0.7071, 0.0, 0.0, 0.7071]))}


def head_frame(parts):
    """An RGB head frame: wood, and a disc per part where the locator's own homography puts its table xy."""
    img = np.zeros((480, 640, 3), np.uint8)
    img[...] = WOOD
    inv = np.linalg.inv(fasten_locate.H)
    for colour, places in parts.items():
        for kind, radius in (("bolt", 11), ("nut", 9)):
            p = inv @ np.array([places[kind][0], places[kind][1], 1.0])
            cv2.circle(img, (int(round(p[0] / p[2])), int(round(p[1] / p[2]))), radius, RGB[colour], -1)
    return img


class World:
    """Two kinematic hands over a table with bolts and nuts; a hand closing round a nut at table height holds it."""

    def __init__(self, parts):
        self.bolts = {c: np.array(p["bolt"], float) for c, p in parts.items()}
        self.nuts = {c: {"xy": np.array(p["nut"], float), "held": None, "in_hand": None} for c, p in parts.items()}
        self.pose = {a: [HOME[a][0].copy(), HOME[a][1].copy()] for a in HOME}
        self.cmd = {"left": 1.0, "right": 1.0}
        self.rows, self.first_head, self.error, self.lowest = 0, head_frame(parts), np.array([0.0004, -0.0003, 0.0]), {}

    def grip_point(self, arm):
        p, q = self.pose[arm]
        return p + fw._rot(q) @ np.array([rf.NUT_IN_HAND[0], 0.0, 0.0])

    def nut_world(self, colour):
        n = self.nuts[colour]
        if n["held"] is None:
            return np.array([n["xy"][0], n["xy"][1], rf.NUT_REST_Z])
        p, q = self.pose[n["held"]]
        return p + fw._rot(q) @ n["in_hand"]

    def set_cmd(self, arm, value):
        was, self.cmd[arm] = self.cmd[arm], float(value)
        g = self.grip_point(arm)
        if value <= 0.4 < was:
            for colour, n in self.nuts.items():
                if n["held"] is None and np.linalg.norm(n["xy"] - g[:2]) < 0.006 and abs(g[2] - rf.NUT_REST_Z) < 0.004:
                    p, q = self.pose[arm]
                    local = fw._rot(q).T @ (np.array([n["xy"][0], n["xy"][1], rf.NUT_REST_Z]) - p)
                    n["held"], n["in_hand"] = arm, np.array([local[0], 0.0, local[2]])   # the fingers centre it along their axis
        if value >= 0.9:
            for colour, n in self.nuts.items():
                if n["held"] == arm:
                    w = self.nut_world(colour)
                    n["xy"], n["held"], n["in_hand"], n["dropped_from"] = w[:2].copy(), None, None, float(w[2])

    def wrist(self, arm, colour):
        p, q = self.pose[arm]
        img = np.zeros((fw.HEIGHT, fw.WIDTH, 3), np.uint8)
        img[...] = WOOD
        for c in self.bolts:
            n = self.nuts[c]
            if n["held"] == arm:
                continue
            if n["held"] is None:
                img[fw._table_nut_mask(p, q, n["xy"], 0.0) > 0] = RGB[c]
        for c, b in self.bolts.items():
            held = self.nuts[c]["in_hand"] if self.nuts[c]["held"] == arm else None
            m = fw.render(p, q, held, b, parts=("head", "shank") if held is None else ("head", "shank", "nut"))
            img[m > 0] = RGB[c]
        return img


class Hand:
    """rescue_fasten's adapter on the world; moves respect the trial's limits by counting rows the same way."""

    def __init__(self, world):
        self.w, self.log = world, []

    def pose(self, arm):
        return self.w.pose[arm][0].copy(), self.w.pose[arm][1].copy()

    def go(self, arm, position, quat, tolerance_m, max_primitives, gripper="keep"):
        p, q = self.w.pose[arm]
        position, quat = np.asarray(position, float), np.asarray(quat, float) / np.linalg.norm(quat)
        dist = float(np.linalg.norm(position - p))
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(quat, q)))))
        primitives = max(1, math.ceil(dist / 0.048), math.ceil(ang / 0.34))
        assert primitives <= max_primitives, (arm, dist, ang, max_primitives)       # the move fits the primitives it was given
        self.w.rows += max(1, math.ceil(dist / 0.02), math.ceil(ang / 0.1))
        self.w.pose[arm] = [position + (self.w.error if dist > 1e-9 else 0.0), quat]
        if gripper == "open":
            self.w.set_cmd(arm, 1.0)
        for colour, n in self.w.nuts.items():
            if n["held"] == arm:
                z = float(self.w.nut_world(colour)[2])
                self.w.lowest[colour] = min(self.w.lowest.get(colour, z), z)

    def hold(self, rows):
        self.w.rows += rows

    def grip(self, arm, closed, rows):
        self.w.rows += rows
        self.w.set_cmd(arm, 0.0 if closed else 1.0)

    def opening(self, arm):
        return 0.5 if any(n["held"] == arm for n in self.w.nuts.values()) else self.w.cmd[arm]

    def command(self, arm):
        return self.w.cmd[arm]

    def read(self, arm, colour, prior_xy, tag):
        self.w.rows += rf.SEAT_SETTLE_ROWS
        p, q = self.w.pose[arm]
        return fw.read(self.w.wrist(arm, colour), colour, p, q, prior_xy)

    def read_table(self, arm, colour, prior_xy, tag):
        self.w.rows += rf.SEAT_SETTLE_ROWS
        p, q = self.w.pose[arm]
        return fw.read_table_nut(self.w.wrist(arm, colour), colour, p, q, prior_xy, search_m=0.03)

    def mark(self, event):
        self.log.append(event)


PARTS = {"red": {"bolt": [-0.30, -0.18], "nut": [-0.38, -0.21]}, "white": {"bolt": [0.28, -0.19], "nut": [-0.35, -0.12]},
         "blue": {"bolt": [0.16, -0.19], "nut": [0.31, -0.09]}}


class ReadingsTest(unittest.TestCase):
    def test_quat_down_is_the_replays_grasp_orientation(self):
        r = fw._rot(rf.quat_down(150.0))
        np.testing.assert_allclose(r[:, 0], [0, 0, -1], atol=1e-9)
        np.testing.assert_allclose(r[:, 1], [math.cos(math.radians(150)), math.sin(math.radians(150)), 0], atol=1e-9)
        # the round-0 replay's left hand over a bolt (truth row): the same frame to a degree
        truth = fw._rot([0.614049, -0.347987, 0.616509, 0.348949])
        self.assertLess(np.abs(truth - r).max(), 0.02)
        self.assertAlmostEqual(rf.finger_yaw(rf.quat_down(210.0)), 210.0, places=6)

    def test_table_parts_finds_five_colours_and_ignores_the_robots_white(self):
        parts = dict(PARTS, pink={"bolt": [-0.17, -0.2], "nut": [0.02, -0.07]}, yellow={"bolt": [0.33, -0.16], "nut": [-0.1, -0.24]})
        img = head_frame(parts)
        inv = np.linalg.inv(fasten_locate.H)
        for x in (-0.46, 0.485):                                         # the wrist cameras' white housings at home
            p = inv @ np.array([x, -0.19, 1.0])
            cv2.circle(img, (int(p[0] / p[2]), int(p[1] / p[2])), 17, RGB["white"], -1)
        found = fasten_locate.table_parts(img)
        self.assertEqual(set(found), set(parts))
        for colour, places in parts.items():
            np.testing.assert_allclose(found[colour]["bolt"], places["bolt"], atol=0.004, err_msg=colour)
            np.testing.assert_allclose(found[colour]["nut"], places["nut"], atol=0.004, err_msg=colour)

    def test_read_table_nut_from_a_coarse_prior(self):
        world = World(PARTS)
        quat = rf.quat_down(150.0)
        world.pose["left"] = [np.array([-0.372, -0.2, rf.NUT_REST_Z + 0.06 + rf.NUT_IN_HAND[0]]), quat]
        out = fw.read_table_nut(world.wrist("left", "red"), "red", *world.pose["left"], [-0.39, -0.195], search_m=0.03)
        self.assertTrue(out["ok"], out)
        np.testing.assert_allclose(out["nut_xy"], PARTS["red"]["nut"], atol=0.0007)


class BodiesTest(unittest.TestCase):
    def test_pick_then_screw_one_nut_with_one_hand(self):
        world, parts = World(PARTS), fasten_locate.table_parts(head_frame(PARTS))
        hand = Hand(world)
        self.assertEqual(rf.pick_nut(hand, "left", "red", parts["red"]["nut"], parts["red"]["bolt"]), "holding_over_bolt")
        self.assertEqual(world.nuts["red"]["held"], "left")
        self.assertLessEqual(world.rows, rf.PICK_ROWS)
        self.assertGreater(world.lowest["red"], rf.BOLT_BASE_Z + 0.0525 + 0.04)       # the carried nut stays clear of every bolt tip
        over = world.nut_world("red")
        self.assertLess(np.linalg.norm(over[:2] - world.bolts["red"]), 0.02)
        before = world.rows
        self.assertEqual(rf.seat_nut(hand, "left", "red", mode="screw", strokes=4), "done")
        self.assertLessEqual(world.rows - before, rf.SEAT_ROWS)
        self.assertLessEqual(world.rows, 400)                                         # pick + 4 strokes fit one trial call
        self.assertIsNone(world.nuts["red"]["held"])
        self.assertLess(np.linalg.norm(world.nuts["red"]["xy"] - world.bolts["red"]), 0.0025)

    def test_a_nut_on_the_other_side_goes_through_the_middle(self):
        world, parts = World(PARTS), fasten_locate.table_parts(head_frame(PARTS))
        hand = Hand(world)
        self.assertEqual(rf.move_nut(hand, "left", "white", parts["white"]["nut"]), "set_down")
        self.assertLessEqual(world.rows, rf.MOVE_ROWS)
        np.testing.assert_allclose(world.nuts["white"]["xy"], rf.MIDDLE_XY, atol=0.002)
        self.assertLess(world.nuts["white"]["dropped_from"], rf.NUT_REST_Z + 0.004)   # set down, not dropped
        self.assertLess(world.pose["left"][0][0], -0.15)                              # the first hand is out of the way
        self.assertEqual(world.cmd["left"], 1.0)
        before = world.rows
        self.assertEqual(rf.pick_nut(hand, "right", "white", rf.MIDDLE_XY, parts["white"]["bolt"]), "holding_over_bolt")
        self.assertLessEqual(world.rows - before, rf.PICK_ROWS)
        self.assertEqual(world.nuts["white"]["held"], "right")
        self.assertEqual(rf.seat_nut(hand, "right", "white", mode="screw", strokes=5), "done")
        self.assertLess(np.linalg.norm(world.nuts["white"]["xy"] - world.bolts["white"]), 0.0025)

    def test_a_missed_grasp_is_reported_and_the_hand_left_open(self):
        world = World(PARTS)
        hand = Hand(world)
        world.set_cmd = lambda arm, value: world.cmd.__setitem__(arm, float(value))   # nothing is ever gripped
        self.assertEqual(rf.pick_nut(hand, "right", "blue", PARTS["blue"]["nut"], PARTS["blue"]["bolt"]), "missed")
        self.assertEqual(world.cmd["right"], 1.0)

    def test_no_nut_in_the_wrist_frame_is_reported(self):
        world = World(PARTS)
        self.assertEqual(rf.pick_nut(Hand(world), "right", "blue", [0.1, -0.1], PARTS["blue"]["bolt"]), "no_nut_reading")


class WholeEpisodeTest(unittest.TestCase):
    def test_all_three_nuts_go_on_and_the_hands_go_home(self):
        world, parts = World(PARTS), fasten_locate.table_parts(head_frame(PARTS))
        hand = Hand(world)
        result = rf.fasten_all(hand, parts)
        self.assertEqual(result, {"red": "done", "blue": "done", "white": "done"})
        for colour in PARTS:
            self.assertIsNone(world.nuts[colour]["held"])
            # mode hook lets the nut go SEAT_HOOK_ACROSS_M off the bolt's axis (this world has no contact: it stays where it was let go)
            self.assertAlmostEqual(float(np.linalg.norm(world.nuts[colour]["xy"] - world.bolts[colour])), rf.SEAT_HOOK_ACROSS_M, delta=0.002, msg=colour)
        order = [e["colour"] for e in hand.log if e.get("event") == "nut"]
        self.assertEqual(order[-1], "white")                                           # the hand-over comes after the same-side nuts
        for arm in HOME:
            np.testing.assert_allclose(world.pose[arm][0], HOME[arm][0], atol=0.002)
            self.assertLess(2 * math.acos(min(1.0, abs(float(np.dot(world.pose[arm][1], HOME[arm][1]))))), 0.02)
            self.assertEqual(world.cmd[arm], 1.0)
        self.assertLess(world.rows, 1500)

    def test_a_nut_that_cannot_be_picked_does_not_stop_the_others(self):
        world, parts = World(PARTS), fasten_locate.table_parts(head_frame(PARTS))
        world.nuts["blue"]["xy"] = np.array([0.1, -0.24])                                # moved since the first frame: not where it is looked for
        result = rf.fasten_all(Hand(world), parts)
        self.assertEqual(result["red"], "done")
        self.assertEqual(result["white"], "done")
        self.assertEqual(result["blue"], "no_nut_reading")


class PartsRoleTest(unittest.TestCase):
    def test_a_nut_whose_blob_is_the_larger_is_not_taken_for_the_bolt(self):
        # round 1c hold-out standard g1 l11: the red nut at (0.429, -0.147), outside the bolts' range, its bolt at (-0.329, -0.150)
        img = np.zeros((480, 640, 3), np.uint8)
        img[...] = WOOD
        inv = np.linalg.inv(fasten_locate.H)
        for xy, radius in (((-0.329, -0.150), 9), ((0.429, -0.147), 11)):          # the bolt's blob smaller than the nut's
            p = inv @ np.array([xy[0], xy[1], 1.0])
            cv2.circle(img, (int(round(p[0] / p[2])), int(round(p[1] / p[2]))), radius, RGB["red"], -1)
        parts = fasten_locate.table_parts(img)["red"]
        np.testing.assert_allclose(parts["bolt"], (-0.329, -0.150), atol=0.004)
        np.testing.assert_allclose(parts["nut"], (0.429, -0.147), atol=0.004)

    def test_two_blobs_in_the_bolts_range_keep_the_larger_as_the_bolt(self):
        parts = fasten_locate.table_parts(head_frame({"red": {"bolt": (-0.25, -0.17), "nut": (0.2, -0.18)}}))["red"]
        np.testing.assert_allclose(parts["bolt"], (-0.25, -0.17), atol=0.004)


class FromAnyStateTest(unittest.TestCase):
    def test_a_hand_holding_a_nut_over_a_bolt_sets_it_down_on_the_free_strip_and_both_go_home(self):
        world = World(PARTS)
        hand = Hand(world)
        self.assertEqual(rf.pick_nut(hand, "left", "red", PARTS["red"]["nut"], PARTS["red"]["bolt"]), "holding_over_bolt")
        world.pose["right"] = [np.array([0.2, -0.2, 1.0]), rf.quat_down(210.0)]            # the other hand somewhere over the table, open
        rf.clear_hands(hand, [p["bolt"] for p in PARTS.values()])
        self.assertIsNone(world.nuts["red"]["held"])
        self.assertLess(world.nuts["red"]["dropped_from"], rf.NUT_REST_Z + 0.004)          # set down, not dropped
        np.testing.assert_allclose(world.nuts["red"]["xy"], rf.CLEAR_SPOT["left"], atol=0.002)   # on the strip: seen apart, both hands reach it
        self.assertTrue(rf.reaches("left", rf.CLEAR_SPOT["left"]) and rf.reaches("right", rf.CLEAR_SPOT["left"]))
        self.assertIn({"event": "cleared", "arm": "left"}, hand.log)
        for arm in HOME:
            np.testing.assert_allclose(world.pose[arm][0], HOME[arm][0], atol=0.002)
            self.assertEqual(world.cmd[arm], 1.0)

    def test_a_closed_hand_low_at_a_bolt_lets_go_there_and_rises(self):
        world = World(PARTS)
        hand = Hand(world)
        bolt = np.asarray(PARTS["red"]["bolt"], float)
        quat = rf.quat_down(150.0)
        # the grip point on the bolt's axis, 8 mm under where a nut resting on the tip has its origin: the nut is down the shank
        world.pose["left"] = [np.array([bolt[0], bolt[1], rf.BOLT_BASE_Z + rf.NUT_ON_TIP_DZ - 0.008 + rf.NUT_IN_HAND[0]]), quat]
        world.cmd["left"] = 0.4
        rf.clear_hands(hand, [p["bolt"] for p in PARTS.values()])
        self.assertIn({"event": "let_go_on_bolt", "arm": "left"}, hand.log)
        self.assertNotIn({"event": "cleared", "arm": "left"}, hand.log)                    # nothing was carried to the strip
        for arm in HOME:
            np.testing.assert_allclose(world.pose[arm][0], HOME[arm][0], atol=0.002)
            self.assertEqual(world.cmd[arm], 1.0)

    def test_a_closed_hand_pressing_a_nut_on_the_tips_edge_carries_it_to_the_strip(self):
        # round 1c, development standard g1 l1, row 159: the grip point 10 mm off the bolt's axis and 5 mm under the resting height
        world = World(PARTS)
        hand = Hand(world)
        bolt = np.asarray(PARTS["red"]["bolt"], float)
        world.pose["left"] = [np.array([bolt[0] - 0.0085, bolt[1] - 0.0055, rf.BOLT_BASE_Z + rf.NUT_ON_TIP_DZ - 0.005 + rf.NUT_IN_HAND[0]]), rf.quat_down(150.0)]
        world.cmd["left"] = 0.4
        rf.clear_hands(hand, [p["bolt"] for p in PARTS.values()])
        self.assertIn({"event": "cleared", "arm": "left"}, hand.log)
        self.assertNotIn({"event": "let_go_on_bolt", "arm": "left"}, hand.log)

    def test_colours_marked_skip_are_left_alone(self):
        world, parts = World(PARTS), fasten_locate.table_parts(head_frame(PARTS))
        parts = {c: dict(p) for c, p in parts.items()}
        parts["blue"]["skip"] = "not_seen_apart"
        result = rf.fasten_all(Hand(world), lambda: parts)
        self.assertEqual(result, {"blue": "not_seen_apart", "red": "done", "white": "done"})
        np.testing.assert_allclose(world.nuts["blue"]["xy"], PARTS["blue"]["nut"])


class OnlineTest(unittest.TestCase):
    def test_pick_and_move_are_registered_observed_only(self):
        from oeh_policy import rescue_skills
        review = {"rescue_cell": True, "guard": {"hold_grip": True, "even_eef": True}, "takeover_program": {"advisory": True, "observed_only": True}}
        value = {"enabled": True, "primitives": ["locate", "nut_pick_obs", "nut_move_obs", "nut_seat_obs", "fasten_all_obs"], "truth_in_cell": False, "model_cells": True,
                 "locate": {"provider": "perception", "socket": "/tmp/x.sock", "prime_label": "parts"}}
        out = rescue_skills.validate_rescue_skills(value, review)
        text = rescue_skills.tool_text({"review": {"rescue_skills": out}})
        for name, rows in (("nut_pick_obs", rf.PICK_ROWS), ("nut_move_obs", rf.MOVE_ROWS)):
            self.assertIn(name, out["primitives"])
            self.assertIn(name, rescue_skills.READ_NO_TRUTH)
            self.assertEqual(rescue_skills.SKILL_ROWS[name], rows)
            self.assertIn(f"api.{name}(arm, colour, near=None)", text)
        self.assertIn("api.fasten_all_obs()", text)
        self.assertEqual(rescue_skills.SKILL_ROWS["fasten_all_obs"], rf.ALL_ROWS)

    def test_locator_keeps_the_first_frames_parts_and_reads_a_lying_nut(self):
        world = World(PARTS)

        class Source:
            def __init__(s, images):
                s.images = images

            def image(s, cam):
                return s.images.get(cam)

        loc = fasten_locate.FastenLocator()
        loc.observe(0, {"left_ee_pose": np.r_[HOME["left"]], "right_ee_pose": np.r_[HOME["right"]]}, Source({"cam_head": world.first_head}))
        quat = rf.quat_down(150.0)
        pose = np.r_[[-0.372, -0.2, rf.NUT_REST_Z + 0.06 + rf.NUT_IN_HAND[0]], quat]
        world.pose["left"] = [pose[:3], quat]
        loc.observe(30, {"left_ee_pose": pose}, Source({"cam_head": np.zeros((480, 640, 3), np.uint8), "cam_left_wrist": world.wrist("left", "red")}))
        parts = loc.locate("parts")["seat"]
        np.testing.assert_allclose(parts["white"]["bolt"], PARTS["white"]["bolt"], atol=0.004)   # kept from the first frame, not the black one
        black = loc.locate("parts", cameras=["cam_head"])["seat"]["white"]
        self.assertEqual((black["from"], black["skip"]), ("first", "not_seen_apart"))             # the black frame shows nothing: left alone
        reading = loc.locate("lying_red", cameras=["cam_left_wrist"], near=[-0.39, -0.2, rf.NUT_REST_Z])
        self.assertTrue(reading["seat"]["ok"])
        np.testing.assert_allclose(reading["pos"][:2], PARTS["red"]["nut"], atol=0.0007)
        moved = {c: dict(p) for c, p in PARTS.items()}
        moved["blue"] = {"bolt": PARTS["blue"]["bolt"], "nut": [0.05, -0.22]}
        loc.observe(60, {"left_ee_pose": pose}, Source({"cam_head": head_frame(moved)}))
        now = loc.locate("parts", cameras=["cam_head"])["seat"]
        self.assertEqual(now["blue"]["from"], "current")
        np.testing.assert_allclose(now["blue"]["nut"], [0.05, -0.22], atol=0.004)                 # a nut that has moved is read where it is now
        np.testing.assert_allclose(now["blue"]["bolt"], PARTS["blue"]["bolt"], atol=0.004)


if __name__ == "__main__":
    unittest.main()
