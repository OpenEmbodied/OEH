"""review.sim_truth (oeh_policy.sim_truth): the simulator-truth channel is absent by default (gateway acknowledgement,
review block, hook unchanged) and, when configured, reads the task's own registered checks without writing, scores a
recorded series as the reward manager does, and drives the hook's truth triggers."""
import copy
import hashlib
import json

import pytest

from oeh_policy.contracts import digest, validate_review
from oeh_policy.deploy import NativeGateway, sim_truth_spec
from oeh_policy.sim_truth import (SimTruthProbe, TruthTriggers, check_name, held_object, recompute_score, tool_center,
                                  truth_carry_slip, truth_release_check, validate_sim_truth)

from test_review_replay import REFERENCE, REFERENCE_DIGEST


# ---------------------------------------------------------------------------------------------- a RoboDojo-shaped env

class Parser:
    """Four functions in the reward manager's tuple form; ``moved`` records whether a call wrote state."""

    def __init__(self, env):
        self.env = env
        self.writes = 0

    def in_box(self, args):
        pos = self.env.poses[args["label_A"]][0]
        return 1.0 if abs(pos[0]) < 0.1 and abs(pos[1]) < 0.1 else 0.0

    def heading(self, args):
        return 1.0 if self.env.poses[args["label_A"]][1] == args["axis"] else 0.0

    def box_up(self, args):
        return 1.0 if self.env.box_up else 0.0

    def gripper_open(self, args):
        return 1.0 if all(v >= args["open_threshold"] for v in self.env.grip.values()) else 0.0

    def moved(self, args):
        if args.get("update"):
            self.writes += 1
        return 1.0


class Manager:
    """RoboDojo's check_once (ee67a14 reward_manager.py:247) over the Parser, with the transition bookkeeping."""

    def __init__(self, env, stages, gradient, success):
        self.parser = Parser(env)
        self.score_list = [list(stages)]
        self.score_meta = [{"mode": "transition", "gradient": list(gradient)}]
        self.check_list = [[list(success)]]
        self.score_completed_count = [0]
        self.calls = 0

    def call(self, check, env_idx):
        self.calls += 1
        name, args = check
        return getattr(self.parser, name)(dict(args))

    def check_once(self, check, env_idx, op="or"):
        if isinstance(check, tuple):
            return self.call(check, env_idx) >= 1
        if op == "or":
            for sub in check:
                reward = 1 if self.check_once(sub, env_idx, op="and") else 0 if isinstance(sub, list) else self.call(sub, env_idx)
                if reward > 0:
                    return True
            return False
        for sub in check:
            reward = 1 if self.check_once(sub, env_idx, op="or") else 0 if isinstance(sub, list) else self.call(sub, env_idx)
            if reward < 1:
                return False
        return True

    def get_score(self):
        return [float(self.score_meta[0]["gradient"][self.score_completed_count[0] - 1]) if self.score_completed_count[0] else 0.0]


class Layout:
    def __init__(self, env):
        self.env = env

    def get_instance_name(self, env_idx, label):
        return label + "_inst" if label in self.env.poses else None

    def get_instance_pose(self, env_idx, inst_name=None, label=None):
        pos, axis = self.env.poses[inst_name[:-len("_inst")]]
        return (list(pos), [1.0, 0.0, 0.0, 0.0])


class Robot:
    def __init__(self, name):
        self.arm_name, self.type, self.gripper_scale = name, "target", (0.0, 0.044)


class Robots:
    def __init__(self, env):
        self.env = env
        self.robot_list = [Robot("left_arm"), Robot("right_arm"), Robot("support")]
        self.robot_list[2].type = "support"

    def get_real_endpose(self, robot):
        return {0: list(self.env.ee[robot.arm_name[:-len("_arm")]]) + [1.0, 0.0, 0.0, 0.0]}

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        return {0: [self.env.grip[robot.arm_name[:-len("_arm")]] * 0.044] * 2}


class Env:
    def __init__(self):
        self.poses = {"car": ([0.5, 0.0, 0.8], "x"), "shoe": ([0.0, 0.0, 0.8], "x"), "box": ([0.0, 0.0, 0.78], "y")}
        self.box_up = True
        self.grip = {"left": 1.0, "right": 1.0}
        self.ee = {"left": [-0.3, 0.3, 1.0], "right": [0.5, 0.0, 0.83]}
        self.success = [False]
        gripper = ("gripper_open", {"open_threshold": 0.8})
        self.reward_manager = Manager(
            self, stages=[[gripper, [self._group("car"), self._group("shoe")]],
                          [gripper, *self._group("car"), *self._group("shoe")]],
            gradient=[10, 100], success=[*self._group("car"), *self._group("shoe"), ("box_up", {}),
                                         ("moved", {"label": "car", "update": True})])
        self.scene_manager = type("Scene", (), {})()
        self.scene_manager.layout_manager = Layout(self)
        self.robot_manager = Robots(self)

    @staticmethod
    def _group(label):
        return [("in_box", {"label_A": label, "label_B": "box", "B_functional_tag": "box_bottom"}),
                [("heading", {"label_A": label, "axis": "x"}), ("heading", {"label_A": label, "axis": "y"})],
                ("box_up", {"label": "box"})]

    def _single_item_score_options(self):
        return [self._group("car"), self._group("shoe")]


SPEC = {"objects": ["car", "shoe", "box"]}


# ---------------------------------------------------------------------------------------------- configuration

def test_validate_sim_truth():
    assert validate_sim_truth({"objects": ["car", "box"]}) == {"objects": ["car", "box"]}
    for bad in ({}, {"objects": []}, {"objects": ["a", "a"]}, {"objects": "car"}, {"objects": ["car"], "x": 1}, 3):
        with pytest.raises(ValueError):
            validate_sim_truth(bad)


def test_without_the_key_the_review_block_and_its_hash_are_unchanged():
    assert digest(validate_review(copy.deepcopy(REFERENCE))) == REFERENCE_DIGEST
    cfg = validate_review({**copy.deepcopy(REFERENCE), "sim_truth": {"objects": ["car"]}})
    assert cfg["sim_truth"] == {"objects": ["car"]} and digest(cfg) != REFERENCE_DIGEST
    with pytest.raises(ValueError):
        validate_review({**copy.deepcopy(REFERENCE), "sim_truth": {"objects": []}})


def test_the_spec_comes_from_the_attempts_frozen_configuration(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"review": {"call_seconds": 1}}))
    env = {"OEH_EVAL_INTERNAL_CONFIG": json.dumps({"policy_config": str(path)})}
    assert sim_truth_spec(env) is None
    assert sim_truth_spec({}) is None
    path.write_text(json.dumps({"review": {"sim_truth": {"objects": ["shoe"]}}}))
    assert sim_truth_spec(env) == {"objects": ["shoe"]}


# ---------------------------------------------------------------------------------------------- the probe

def test_the_probe_reads_the_tasks_own_checks_without_writing():
    env = Env()
    probe = SimTruthProbe(env, SPEC)
    assert probe.describe()["groups"] == {"car": [check_name(c) for c in env._group("car")],
                                          "shoe": [check_name(c) for c in env._group("shoe")]}
    assert probe.describe()["objects"] == {"car": "car_inst", "shoe": "shoe_inst", "box": "box_inst"}
    truth = probe.read()
    assert truth["objects"]["shoe"]["qualifies"] is True
    assert truth["objects"]["car"]["qualifies"] is False
    assert truth["objects"]["car"]["checks"] == {
        "in_box(label_A=car, label_B=box, B_functional_tag=box_bottom)": False,
        "any(heading(label_A=car, axis=x), heading(label_A=car, axis=y))": True, "box_up(label=box)": True}
    assert "qualifies" not in truth["objects"]["box"] and truth["objects"]["box"]["pos"] == [0.0, 0.0, 0.78]
    assert truth["stages"] == [True, False] and truth["success_checks"][:3] == [False, True, True]
    assert truth["arms"] == {"left": {"pos": [-0.3, 0.3, 1.0], "quat": [1.0, 0.0, 0.0, 0.0], "opening": 1.0},
                             "right": {"pos": [0.5, 0.0, 0.83], "quat": [1.0, 0.0, 0.0, 0.0], "opening": 1.0}}
    assert truth["stage_count"] == 0 and truth["score_cached"] == 0.0 and truth["success"] is False
    # Reading is a read: the parser's update flag was turned off, nothing moved between two reads.
    assert env.reward_manager.parser.writes == 0
    assert probe.read() == truth
    env.poses["car"] = ([0.05, 0.0, 0.8], "x")
    assert probe.read()["objects"]["car"]["qualifies"] is True
    assert probe.read()["stages"] == [True, True]


def test_a_missing_object_and_a_failing_read_are_recorded_not_raised():
    env = Env()
    probe = SimTruthProbe(env, {"objects": ["car", "ghost"]})
    assert probe.read()["objects"]["ghost"] == {"missing": True}
    env.poses["car"] = None
    assert set(probe.safe_read()) == {"error"}


# ---------------------------------------------------------------------------------------------- the gateway

class Log:
    def __init__(self):
        self.events = []

    def append(self, kind, payload):
        self.events.append((kind, payload))


class Client:
    def __init__(self):
        self.calls = []

    def call(self, func_name, obs=None):
        self.calls.append((func_name, copy.deepcopy(obs)))
        if func_name == "before_action":
            return {"action_sha256": "x", "trace_id": "t"}
        return []


class SimEnv:
    def __init__(self, obs):
        self.obs = obs

    def get_obs(self):
        return copy.deepcopy(self.obs)

    def take_action(self, action):
        return None


def test_without_a_probe_the_acknowledgement_is_the_one_it_always_was(observation):
    client = Client()
    gateway = NativeGateway(SimEnv(observation), client, Log())
    gateway.take_action({"a": 1})
    gateway.get_obs()
    name, obs = client.calls[-1]
    assert name == "after_action" and set(obs) == {"ticket", "action", "state", "terminal"}


def test_with_a_probe_the_truth_rides_on_the_acknowledgement(observation):
    client = Client()
    gateway = NativeGateway(SimEnv(observation), client, Log(), truth=SimTruthProbe(Env(), SPEC))
    gateway.take_action({"a": 1})
    gateway.get_obs()
    name, obs = client.calls[-1]
    assert name == "after_action" and set(obs) == {"ticket", "action", "state", "terminal", "sim_truth"}
    assert obs["sim_truth"]["objects"]["shoe"]["qualifies"] is True
    # The projected observation itself carries nothing of it.
    assert "sim_truth" not in gateway.get_obs()


# ---------------------------------------------------------------------------------------------- offline scoring

def step(stages, success):
    return {"stages": stages, "success_checks": success}


def test_recompute_score_follows_the_transition_rule_and_the_success_gate():
    gradient = [10, 25, 50, 100]
    # One stage per step, in order: three stages pass at once, yet only one advances per step.
    series = [step([True, True, True, False], [False]), step([True, True, True, False], [False]),
              step([True, True, True, False], [False])]
    assert recompute_score(series, gradient)["score"] == 50 and recompute_score(series, gradient)["stage_steps"] == [0, 1, 2]
    # The last tier counts only with success; without it the score falls back one tier.
    series = series + [step([True] * 4, [False])]
    assert recompute_score(series, gradient)["score"] == 50
    series = series + [step([True] * 4, [True])]
    out = recompute_score(series, gradient)
    assert out["score"] == 100 and out["success"] and out["success_step"] == 4
    # A stage passed once is kept (monotone), as score_completed_count is.
    series = [step([True, False], [False]), step([False, False], [False])]
    assert recompute_score(series, [15, 100])["score"] == 15
    assert recompute_score([step([], [False])], [])["score"] == 0.0
    assert recompute_score([step([], [True])], [])["score"] == 100.0
    # 100 as the only tier and no success: 0.
    assert recompute_score([step([True], [False])], [100])["score"] == 0.0


# ---------------------------------------------------------------------------------------------- the truth triggers

def packet(decision, grip_right=0.5, pos_right=(0.35, 0.0, 1.05), prev=None):
    return {"decision": decision, "native_step": 10 * decision, "request_id": f"r{decision}",
            "current_eef": {"left": {"gripper_command": 1.0, "position": [-0.3, 0.3, 1.0], "rpy_deg": [0, 0, 0]},
                            "right": {"gripper_command": grip_right, "position": list(pos_right), "rpy_deg": [0, 0, 0]}},
            "review_guard": {"release_looked": True, "release_rows": {"right": 3}},
            "previous_result": prev, "remaining_steps": 500, "task_started": True}


def truth_at(car_pos, right_pos, qualifies=False):
    return {"native_step": 0,
            "objects": {"car": {"pos": list(car_pos), "quat": [1, 0, 0, 0], "qualifies": qualifies,
                                "checks": {"in_box": qualifies, "heading": True}},
                        "box": {"pos": [0.0, 0.0, 0.78], "quat": [1, 0, 0, 0]}},
            "arms": {"left": {"pos": [-0.3, 0.3, 1.0], "quat": [1, 0, 0, 0], "opening": 1.0},
                     "right": {"pos": list(right_pos), "quat": [1, 0, 0, 0], "opening": 0.5}}}  # tool centre = pos + 0.15 x


def test_truth_release_check_fires_only_when_the_held_object_fails_its_own_rules():
    params = {"min_hold": 0.75, "min_z": 0.97, "rows_ahead": 8}
    p = packet(3)
    bad = truth_at((0.5, 0.0, 1.02), (0.35, 0.0, 1.05))
    out = truth_release_check(p, [], params, bad, [])
    assert out == {"why": "release_looked", "release_rows": {"right": 3},
                   "arms": {"right": {"object": "car", "failed_checks": ["in_box"], "distance_m": 0.03}}}
    assert truth_release_check(p, [], params, truth_at((0.5, 0.0, 1.02), (0.35, 0.0, 1.05), qualifies=True), []) is None
    assert truth_release_check(p, [], params, truth_at((0.9, 0.0, 0.8), (0.35, 0.0, 1.05)), []) is None  # nothing held
    assert truth_release_check(packet(3, grip_right=1.0), [], params, bad, []) is None  # not holding
    assert truth_release_check(p, [], params, None, []) is None
    assert truth_release_check(p, [], params, {"error": "x"}, []) is None


def test_truth_carry_slip_fires_on_an_object_left_behind_the_closed_gripper():
    from oeh_policy.sim_truth import summary
    params = {"min_hold": 0.75, "hold_radius_m": 0.12, "max_mismatch_m": 0.03}
    before_p, before_t = packet(2, pos_right=(0.35, 0.0, 1.05)), truth_at((0.5, 0.0, 1.02), (0.35, 0.0, 1.05))
    now_p = packet(3, pos_right=(0.05, 0.0, 1.05))
    carried = truth_at((0.2, 0.0, 1.02), (0.05, 0.0, 1.05))
    assert truth_carry_slip(now_p, [summary(before_p)], params, carried, [before_t]) is None
    dropped = truth_at((0.5, 0.0, 0.80), (0.05, 0.0, 1.05))
    out = truth_carry_slip(now_p, [summary(before_p)], params, dropped, [before_t])
    assert out == {"arms": {"right": {"object": "car", "mismatch_m": 0.372, "object_to_tcp_m": 0.391}}}
    assert truth_carry_slip(now_p, [], params, dropped, []) is None
    assert truth_carry_slip(packet(3, grip_right=1.0), [summary(before_p)], params, dropped, [before_t]) is None


def test_the_triggers_remember_packets_and_their_truth():
    triggers = TruthTriggers({"min_hold": 0.75, "min_z": 0.97, "rows_ahead": 8, "max_mismatch_m": 0.03})
    assert triggers.at_packet(packet(0), None) == {}  # without the channel the truth triggers are silent
    bad = truth_at((0.5, 0.0, 1.02), (0.35, 0.0, 1.05))
    fired = triggers.at_packet(packet(1), bad)
    assert list(fired) == ["truth_release_check"]
    assert fired["truth_release_check"]["arms"]["right"]["failed_checks"] == ["in_box"]
    assert triggers.truth_history[-1] == bad
    dropped = truth_at((0.5, 0.0, 0.80), (0.05, 0.0, 1.05))
    fired = triggers.at_packet(packet(2, pos_right=(0.05, 0.0, 1.05)), dropped)
    assert list(fired) == ["truth_carry_slip"]


def test_the_tool_centre_sits_along_the_links_x_axis():
    assert tool_center({"pos": [0.0, 0.0, 1.0], "quat": [1, 0, 0, 0]}) == [0.15, 0.0, 1.0]
    turned = tool_center({"pos": [0.0, 0.0, 1.0], "quat": [0.7071068, 0, 0, 0.7071068]})  # 90 deg about z
    assert [round(v, 3) for v in turned] == [0.0, 0.15, 1.0]
    truth = truth_at((0.5, 0.0, 1.02), (0.35, 0.0, 1.05))
    assert held_object(truth, "right", 0.12) == ("car", pytest.approx(0.03))
    assert held_object(truth, "right", 0.02) is None


def test_trigger_checks_are_read_one_by_one_and_only_when_written():
    assert "trigger_checks" not in validate_sim_truth({"objects": ["car"]})
    assert validate_sim_truth({"objects": ["car"], "trigger_checks": True})["trigger_checks"] is True
    with pytest.raises(ValueError, match="trigger_checks"):
        validate_sim_truth({"objects": ["car"], "trigger_checks": 1})
    assert check_name(("is_garment", {"label": "target", "point_A": "left_sleeve", "point_B": "right_chest"})) == (
        "is_garment(label=target, point_A=left_sleeve, point_B=right_chest)")


def test_paired_scoring_entries_read_as_their_checks():
    """RoboDojo's paired mode stores (checks, score) per entry (reward_manager._set_score_entries): the probe's stages are
    the checks, AND within each (store_laptop_and_headphones: headset 20, laptop 80)."""
    env = Env()
    gripper = ("gripper_open", {"open_threshold": 0.8})
    rm = env.reward_manager
    rm.score_list = [[([gripper, ("box_up", {})], 20), ([gripper, ("heading", {"label_A": "car", "axis": "x"})], 80)]]
    rm.score_meta = [{"mode": "paired", "gradient": [20, 80]}]
    probe = SimTruthProbe(env, SPEC)
    described = probe.describe()
    assert described["score_mode"] == "paired" and described["gradient"] == [20, 80]
    assert described["stages"][0] == [check_name(gripper), check_name(("box_up", {}))]
    assert probe.read()["stages"] == [True, True]
    env.box_up = False
    assert probe.read()["stages"] == [False, True]


def test_recompute_score_paired_sums_each_entry_once():
    series = [{"stages": [True, False]}, {"stages": [False, False]}, {"stages": [False, True], "success_checks": [True]}]
    out = recompute_score(series, [20, 80], mode="paired")
    assert out == {"score": 100.0, "stage_count": 2, "success": True, "stage_steps": [0, 2], "success_step": 2}
    assert recompute_score(series[:2], [20, 80], mode="paired")["score"] == 20.0

