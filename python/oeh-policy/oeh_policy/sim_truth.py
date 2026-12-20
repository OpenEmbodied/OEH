"""Simulator ground truth as a read-only development channel (``review.sim_truth``).

The RoboDojo reward manager scores an episode from the simulator's own object poses and its geometric rules
(``env/reward_manager/func_parser.py`` at ee67a14: ``is_pointA_in_B_functional_bbox``, ``is_axis_aligned``,
``is_axis_up``, ``is_all_gripper_open``, ``all_robot_back_to_origin``). This module reads that truth on the simulator
side (``SimTruthProbe``, constructed in ``oeh_policy.deploy`` next to the native gateway) and ships it with the native
step's acknowledgement to the policy runtime, which records it per teacher packet (event ``sim_truth``) and hands it to the truth triggers
(``truth_release_check``, ``truth_carry_slip``; on exp/review-ladder their consumer is ``oeh_policy.rescue_auto``).
Nothing here is shown to the model.

Absent ``review.sim_truth`` nothing runs: the gateway sends the acknowledgement it always sent, the runtime emits
no ``sim_truth`` event, no trigger runs, and the validated review block, packets and identity are the baseline's.

The probe evaluates the task's own registered checks with the reward manager's ``check_once`` (the task file's
tuples, unchanged): every score stage (``score_list``), every entry of the success condition list (``check_list`` as
registered by ``run_reward``), and, on tasks that expose per-object check groups (``_single_item_score_options``,
pack_objects_into_box), each object's group and its entries. Every function it calls is a read: none of them updates
the parser's ``pre_state`` (``is_moved(update=True)`` is rewritten to ``update=False`` before the call).

``recompute_score`` applies the reward manager's ``transition`` scoring and its success gate (``_score_for_state`` at
ee67a14) to a per-step series of those evaluations, so a recorded episode's native score can be recomputed from the
truth alone (hypothesis H2a in experiments/gen-experience/sim-truth).
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import math

SCHEMA = "oeh.sim_truth.v1"
KEYS = {"objects"}
OPTIONAL = {"scene", "trigger_checks"}  # scene: review.rescue_skills: rest poses and the box's geometry with each read;
# trigger_checks: each registered trigger check on its own (fold_clothes judges only in triggers), for offline labels
ARMS = ("left", "right")
TARGET = "target"


def enabled(cfg) -> bool:
    """The row truth.sim_probe (oeh_policy.plugins.registry): review.sim_truth is set."""
    review = cfg.get("review") or {}
    return isinstance(review, Mapping) and review.get("sim_truth") is not None


def probe(task_env, spec):
    """The row's constructor, as oeh_policy.deploy builds it next to the native gateway."""
    return SimTruthProbe(task_env, spec)


def validate_sim_truth(value) -> dict:
    """``review.sim_truth``: the object labels (the task file's ``label`` names) whose poses and judgements the probe
    reports. Nothing else is configurable: the rules are the task's own."""
    if not isinstance(value, Mapping) or not KEYS <= set(value) <= KEYS | OPTIONAL:
        raise ValueError(f"review.sim_truth takes exactly {sorted(KEYS)}")
    labels = value["objects"]
    if (not isinstance(labels, list) or not labels or not all(isinstance(x, str) and x for x in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("review.sim_truth.objects must be a non-empty list of distinct object labels")
    if "scene" in value and type(value["scene"]) is not bool:
        raise ValueError("review.sim_truth.scene must be boolean")
    if "trigger_checks" in value and type(value["trigger_checks"]) is not bool:
        raise ValueError("review.sim_truth.trigger_checks must be boolean")
    return {"objects": list(labels), **({"scene": value["scene"]} if value.get("scene") else {}),
            **({"trigger_checks": True} if value.get("trigger_checks") else {})}


# ---------------------------------------------------------------------------------------------- numbers

def _floats(values, digits=6):
    out = []
    for x in _flat(values):
        out.append(round(float(x), digits))
    return out


def _flat(values):
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        for item in values:
            yield from _flat(item)
    else:
        yield values


def _arm_key(name) -> str | None:
    text = str(name).lower()
    for arm in ARMS:
        if arm in text:
            return arm
    return None


def _no_update(check):
    """The same check with every ``update: True`` argument turned off: the probe never writes ``pre_state``."""
    if isinstance(check, tuple):
        name, args = check
        if isinstance(args, Mapping) and args.get("update"):
            args = {**args, "update": False}
        return (name, args)
    if isinstance(check, list):
        return [_no_update(item) for item in check]
    return check


def check_name(check) -> str:
    """A short name for one registered check: the function and the arguments that distinguish it."""
    if isinstance(check, list):
        return "any(" + ", ".join(check_name(item) for item in check) + ")"
    name, args = check
    parts = []
    for key in ("label", "label_A", "label_B", "label_list", "labels", "B_functional_tag", "axis", "axis_A",
                "world_axis", "align_threshold", "threshold", "xy_threshold", "in_order", "open_threshold", "point_A", "point_B",
                "arm_tag"):
        if key in args and args[key] is not None and not callable(args[key]):
            parts.append(f"{key}={args[key]}")
    return name + ("(" + ", ".join(parts) + ")" if parts else "")


# ---------------------------------------------------------------------------------------------- the probe

class SimTruthProbe:
    """One environment slot's ground truth, read on demand. Construct after the episode's reset (the registered
    checks exist from then on); ``read()`` after any native step returns that step's post-step truth."""

    def __init__(self, env, spec: Mapping, env_idx: int = 0):
        self.env, self.env_idx = env, env_idx
        self.spec = validate_sim_truth(spec)
        self.rm = env.reward_manager
        self.lm = env.scene_manager.layout_manager
        self.robots = env.robot_manager
        self.instances = {label: self.lm.get_instance_name(env_idx, label) for label in self.spec["objects"]}
        meta = self.rm.score_meta[env_idx] if getattr(self.rm, "score_meta", None) else {}
        self.score_mode = meta.get("mode")
        self.gradient = list(meta.get("gradient") or [])
        stages = self.rm.score_list[env_idx] if self.score_mode is not None else []
        if self.score_mode == "paired":  # (checks, score) per entry, each scored on its own (store_laptop_and_headphones)
            stages = [checks for checks, _ in stages]
        self.stages = [_no_update(list(stage)) for stage in stages]
        registered = self.rm.check_list[env_idx]
        self.success_checks = _no_update(list(registered[0])) if registered else []
        self.groups = {}  # object label -> its check group (pack_objects_into_box)
        options = getattr(env, "_single_item_score_options", None)
        if callable(options):
            for group in options():
                label = _group_label(group)
                if label is not None:
                    self.groups[label] = _no_update(list(group))
        self.trigger_checks = {}  # review.sim_truth.trigger_checks: name -> check, kept here since a met trigger is popped
        if self.spec.get("trigger_checks"):
            for conditions, checks, *_ in self.rm.trigger_check_list[env_idx]:
                self.trigger_checks.update({check_name(c): _no_update(c) for c in [*conditions, *checks]})
            for conditions, *_ in self.rm.trigger_query_list[env_idx]:
                self.trigger_checks.update({check_name(c): _no_update(c) for c in conditions})
        self.rest = None  # review.sim_truth.scene: each object's pose now, before the episode's first row
        self.box = (None, None)  # the box's pose when its geometry was last computed, and that geometry
        if self.spec.get("scene"):
            self.rest = {}
            for label, inst in self.instances.items():
                if inst is not None:
                    pos, rot = self.lm.get_instance_pose(inst_name=inst, env_idx=env_idx)
                    self.rest[label] = {"pos": _floats(pos), "quat": _floats(rot)}

    def describe(self) -> dict:
        return {"schema": SCHEMA, "objects": dict(self.instances), "score_mode": self.score_mode,
                "gradient": self.gradient, "stages": [[check_name(c) for c in stage] for stage in self.stages],
                "success_checks": [check_name(c) for c in self.success_checks],
                "groups": {label: [check_name(c) for c in group] for label, group in self.groups.items()}}

    def _check(self, check) -> bool:
        return bool(self.rm.check_once(check, self.env_idx))

    def _group(self, group) -> dict:
        checks = {check_name(c): self._check(c) for c in group}
        return {"qualifies": all(checks.values()), "checks": checks}

    def read(self) -> dict:
        e = self.env_idx
        objects = {}
        for label, inst in self.instances.items():
            if inst is None:
                objects[label] = {"missing": True}
                continue
            pos, rot = self.lm.get_instance_pose(inst_name=inst, env_idx=e)
            entry = {"pos": _floats(pos), "quat": _floats(rot)}
            if label in self.groups:
                entry.update(self._group(self.groups[label]))
            objects[label] = entry
        arms = {}
        for robot in self.robots.robot_list:
            if getattr(robot, "type", TARGET) != TARGET:
                continue
            arm = _arm_key(robot.arm_name) or str(robot.arm_name)
            pose = self.robots.get_real_endpose(robot)[e]
            pose = _floats(pose)
            raw = self.robots.get_end_effector_real_val(robot=robot, env_idx_list=[e])[e]
            raw = sum(_flat(raw)) / max(1, len(list(_flat(raw)))) if not isinstance(raw, (int, float)) else raw
            scale = getattr(robot, "gripper_scale", (0.0, 1.0))
            opening = (float(raw) - float(scale[0])) / (float(scale[1]) - float(scale[0]))
            arms[arm] = {"pos": pose[:3], "quat": pose[3:7], "opening": round(opening, 4)}
        truth = {"objects": objects, "arms": arms,
                 "stages": [all(self._check(c) for c in stage) for stage in self.stages],
                 "success_checks": [self._check(c) for c in self.success_checks],
                 "stage_count": int(self.rm.score_completed_count[e]) if self.score_mode is not None else None,
                 "success": bool(self.env.success[e]) if hasattr(self.env, "success") else None}
        try:
            cached = self.rm.get_score()
            truth["score_cached"] = float(cached[e]) if cached is not None else None
        except Exception as exc:  # noqa: BLE001 - a development read never ends the episode
            truth["score_cached"] = None
            truth["score_error"] = type(exc).__name__
        if self.rest is not None:
            truth["scene"] = self._scene(objects.get("box"))
        if self.trigger_checks:
            truth["trigger_checks"] = {name: self._check(c) for name, c in self.trigger_checks.items()}
        return truth

    def _scene(self, box) -> dict:
        """What a rescue primitive needs besides the poses. The geometry is computed again only when the box moved."""
        scene = {"rest": self.rest, "box": None}
        if not box or box.get("missing"):
            return scene
        key = (tuple(box["pos"]), tuple(box["quat"]))
        if self.box[0] != key:
            try:
                self.box = (key, box_geometry(self.env, self.env_idx))
            except Exception as exc:  # noqa: BLE001 - recorded, never raised
                self.box = (None, None)
                scene["error"] = f"{type(exc).__name__}: {exc}"[:300]
        scene["box"] = self.box[1]
        return scene

    def safe_read(self) -> dict:
        try:
            return self.read()
        except Exception as exc:  # noqa: BLE001 - recorded, never raised: the native episode comes first
            return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def box_geometry(env, env_idx=0) -> dict | None:
    """The box's bottom corners (functional points 'box_bottom'), its centre, bottom and top heights, and the lid direction
    when the metadata exposes a lid; None without a box."""
    lm = env.scene_manager.layout_manager
    inst = lm.get_instance_name(label="box", env_idx=env_idx)
    if inst is None:
        return None
    meta = lm.get_instance_metadata(inst_name=inst, env_idx=env_idx)
    points = lm.get_functional_points(tag="box_bottom", type="passive", config=meta, ret="list", obj_name=inst,
                                      env_idx=env_idx)
    pos = _floats(lm.get_instance_pose(inst_name=inst, env_idx=env_idx)[0], 9)
    out = {"instance": inst, "bottom": [[float(v) for v in p[:3]] for p in points], "center": pos}
    if points:
        xyz = [[float(v) for v in p[:3]] for p in points]
        out["center"] = [sum(p[axis] for p in xyz) / len(xyz) for axis in range(3)]
        out["bottom_z"] = out["center"][2]
    else:
        out["bottom_z"] = pos[2]
    height = _box_height(meta)
    out["top_z"] = out["bottom_z"] + (height if height else 0.15)
    out["height_source"] = "metadata" if height else "default_0.15"
    out["lid_dir"] = _lid_dir(lm, inst, meta, env_idx, out)
    return out


def _box_height(meta):
    # RoboDojo asset metadata: geometry.bbox = [x, y, z] extents (the box asset: 0.17 x 0.29 x 0.18 m).
    try:
        bbox = list(_flat(meta["geometry"]["bbox"]))
        return float(bbox[2]) if len(bbox) >= 3 else None
    except Exception:  # noqa: BLE001
        return None


def _lid_dir(lm, inst, meta, env_idx, out):
    """A horizontal unit vector from the box centre toward its lid, from any functional point whose tag names a lid; None
    when the metadata names none (then box_approach comes straight down over the centre)."""
    try:
        for kind in ("passive", "active"):
            for tag in (meta.get(kind, {}).get("functional", {}) or {}):
                if "lid" in tag.lower() or "cover" in tag.lower():
                    points = lm.get_functional_points(tag=tag, type=kind, config=meta, ret="list", obj_name=inst,
                                                      env_idx=env_idx)
                    if points:
                        x = sum(float(p[0]) for p in points) / len(points) - out["center"][0]
                        y = sum(float(p[1]) for p in points) / len(points) - out["center"][1]
                        norm = math.hypot(x, y)
                        if norm > 1e-6:
                            return [x / norm, y / norm, 0.0]
    except Exception:  # noqa: BLE001
        return None
    return None


def _group_label(group):
    for check in group:
        if isinstance(check, tuple):
            args = check[1]
            label = args.get("label_A") or args.get("label")
            if isinstance(label, str):
                return label
    return None


# ---------------------------------------------------------------------------------------------- scoring offline

def recompute_score(series, gradient, success_gate=True, mode="transition") -> dict:
    """The reward manager's transition score over a per-step series of truth reads (``stages`` and
    ``success_checks`` per step, in native step order), as ``_evaluate_score_entries`` (one stage per step, in order)
    and ``_score_for_state`` (the last tier only on success) compute it at ee67a14. ``success`` is the success
    condition list satisfied at some step (``check_list`` popped), the task's own ``run_reward`` registration.
    Without a gradient the task has no stages: the score is 100 on success, else 0. ``mode="paired"``: each entry is
    scored on its own the first step it passes (``score_achieved``), the score their sum."""
    if mode == "paired":
        passed = {}
        success_step = None
        for index, step in enumerate(series):
            for k, ok in enumerate(step.get("stages") or []):
                if ok and k not in passed:
                    passed[k] = index
            checks = step.get("success_checks")
            if success_step is None and checks and all(checks):
                success_step = index
        return {"score": float(sum(gradient[k] for k in passed if k < len(gradient))), "stage_count": len(passed),
                "success": success_step is not None, "stage_steps": [passed[k] for k in sorted(passed)], "success_step": success_step}
    count = 0
    success = False
    stage_steps = []
    success_step = None
    for index, step in enumerate(series):
        stages = step.get("stages") or []
        if count < len(stages) and stages[count]:
            count += 1
            stage_steps.append(index)
        checks = step.get("success_checks")
        if not success and checks and all(checks):
            success = True
            success_step = index
    if not gradient:
        return {"score": 100.0 if success else 0.0, "stage_count": 0, "success": success,
                "stage_steps": stage_steps, "success_step": success_step}
    if count == 0:
        score = 0.0
    else:
        n = min(count, len(gradient))
        current = float(gradient[n - 1])
        if success or not success_gate or current != 100:
            score = current
        elif n - 1 == 0:
            score = 0.0
        else:
            score = float(gradient[n - 2])
    return {"score": score, "stage_count": count, "success": success, "stage_steps": stage_steps,
            "success_step": success_step}



# ---------------------------------------------------------------------------------------------- packet readers
# (exp/same-state-retry's experience hook helpers, inlined: this tree has no experience hook)

HISTORY = 8  # packets the triggers remember


def _arm(packet, arm) -> dict:
    cur = (packet.get("current_eef") or {}).get(arm) or {}
    return {"grip": cur.get("gripper_command"), "pos": cur.get("position"), "rpy": cur.get("rpy_deg"),
            "home": ((packet.get("home_offset") or {}).get(arm) or {}).get("distance_m")}


def summary(packet) -> dict:
    """What the triggers remember of a packet."""
    previous = packet.get("previous_result") or {}
    assessment = previous.get("assessment") or {}
    return {"decision": packet.get("decision"), "native_step": packet.get("native_step"),
            "arms": {arm: _arm(packet, arm) for arm in ARMS},
            "prev": {k: previous.get(k) for k in ("decision", "mode", "requested_steps", "executed_steps", "source")},
            "status": assessment.get("execution_status"), "stall": False}


def release_ahead(packet, history, params) -> dict | None:
    """The packet after a release_check stop (the guard's ``release_looked``) while an arm still grips (command at
    most ``min_hold``) above ``min_z``: the next decision lets the release happen or corrects it. Without a guard
    status the fallback is a proposal that opens such an arm within ``rows_ahead`` rows."""
    guard = packet.get("review_guard")
    hold, floor = params.get("min_hold", 0.75), params.get("min_z", 0.0)
    holding = [arm for arm in ARMS if (_arm(packet, arm)["grip"] or 1.0) <= hold
               and (_arm(packet, arm)["pos"] or [0, 0, 0])[2] >= floor]
    if not holding:
        return None
    if guard is not None:
        if not guard.get("release_looked"):
            return None
        rows = {arm: (guard.get("release_rows") or {}).get(arm) for arm in holding}
        return {"why": "release_looked", "arms": holding, "release_rows": rows}
    diagnostics = (packet.get("student_proposal") or {}).get("diagnostics") or {}
    ahead = params.get("rows_ahead", 8)
    soon = {arm: diagnostics.get(arm, {}).get("opens_at_row") for arm in holding}
    soon = {arm: row for arm, row in soon.items() if row is not None and row <= ahead}
    if soon:
        return {"why": "opens_at_row", "arms": sorted(soon), "release_rows": soon}
    return None


class TruthTriggers:
    """The two truth triggers over a packet sequence (what exp/same-state-retry's hook did with them): ``at_packet``
    returns ``{kind: measured}`` for the triggers that fire on this packet and remembers the packet and its truth."""

    def __init__(self, params=None):
        self.params = dict(params or {})
        self.history, self.truth_history = [], []

    def at_packet(self, packet, truth) -> dict:
        fired = {}
        for kind, function in TRUTH_TRIGGERS.items():
            measured = function(packet, self.history, self.params, truth, self.truth_history)
            if measured is not None:
                fired[kind] = measured
        self.history = (self.history + [summary(packet)])[-HISTORY:]
        self.truth_history = (self.truth_history + [copy.deepcopy(truth)])[-HISTORY:]
        return fired


# ---------------------------------------------------------------------------------------------- hook triggers

# The reported arm pose is RoboDojo's ee link (the wrist flange). Over the 12 pack_objects_into_box OFF episodes
# (experiments/gen-experience/sim-truth, 3533 held steps) a held object's centre sits 0.15 m along the link's local x
# axis (per arm and object 0.145-0.160 m, spread about 0.02 m): the tool centre point used by held_object.
TCP_OFFSET = (0.15, 0.0, 0.0)


def tool_center(pose) -> list | None:
    """The tool centre point of an arm pose ({pos, quat(wxyz)}): pos + R(quat) @ TCP_OFFSET."""
    if not pose or not pose.get("pos"):
        return None
    p = [float(x) for x in pose["pos"][:3]]
    q = pose.get("quat")
    if not q or len(q) < 4:
        return [p[0] + TCP_OFFSET[0], p[1] + TCP_OFFSET[1], p[2] + TCP_OFFSET[2]]
    w, x, y, z = [float(v) for v in q[:4]]
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return [p[i] + sum(r[i][j] * TCP_OFFSET[j] for j in range(3)) for i in range(3)]


def held_object(truth, arm, radius) -> tuple[str, float] | None:
    """The spec object nearest to ``arm``'s tool centre point within ``radius`` metres, or None."""
    if not truth or "error" in truth:
        return None
    tcp = tool_center((truth.get("arms") or {}).get(arm))
    if tcp is None:
        return None
    best = None
    for label, entry in (truth.get("objects") or {}).items():
        if entry.get("missing") or not entry.get("pos"):
            continue
        d = math.dist(entry["pos"][:3], tcp)
        if d <= radius and (best is None or d < best[1]):
            best = (label, d)
    return best


def truth_release_check(packet, history, params, truth, truth_history) -> dict | None:
    """A release is ahead (``release_ahead``'s condition on the packet) and the held object, by the simulator's own
    rules, does not qualify where it is now. Reports the failing checks."""
    ahead = release_ahead(packet, history, params)
    if ahead is None or not truth or "error" in truth:
        return None
    radius = params.get("hold_radius_m", 0.12)
    failing = {}
    for arm in ahead["arms"]:
        held = held_object(truth, arm, radius)
        if held is None:
            continue
        entry = truth["objects"][held[0]]
        if entry.get("qualifies") is False:
            failing[arm] = {"object": held[0], "failed_checks": [k for k, v in entry["checks"].items() if not v],
                            "distance_m": round(held[1], 3)}
    if not failing:
        return None
    return {"why": ahead["why"], "release_rows": ahead.get("release_rows"), "arms": failing}


def truth_carry_slip(packet, history, params, truth, truth_history) -> dict | None:
    """Since the previous packet an arm kept its grip command closed (at most ``min_hold``) but the object it held
    then moved differently from the tool centre point by more than ``max_mismatch_m``: it slipped or was left behind."""
    if not truth or "error" in truth or not truth_history or not history:
        return None
    before = truth_history[-1]
    if not before or "error" in before:
        return None
    hold, radius, limit = params.get("min_hold", 0.75), params.get("hold_radius_m", 0.12), params.get("max_mismatch_m", 0.03)
    slipped = {}
    for arm in ARMS:
        grip_now = _arm(packet, arm)["grip"]
        grip_then = history[-1]["arms"][arm]["grip"]
        if grip_now is None or grip_then is None or grip_now > hold or grip_then > hold:
            continue
        held = held_object(before, arm, radius)
        if held is None:
            continue
        label = held[0]
        now_obj = (truth.get("objects") or {}).get(label) or {}
        now_arm = (truth.get("arms") or {}).get(arm) or {}
        if not now_obj.get("pos") or not now_arm.get("pos"):
            continue
        d_obj = [a - b for a, b in zip(now_obj["pos"][:3], before["objects"][label]["pos"][:3])]
        # The tool centre's displacement, not the link's: a wrist turn moves a held object's centre with the fingers.
        d_arm = [a - b for a, b in zip(tool_center(now_arm), tool_center(before["arms"][arm]))]
        mismatch = math.dist(d_obj, d_arm)
        if mismatch > limit:
            slipped[arm] = {"object": label, "mismatch_m": round(mismatch, 3),
                            "object_to_tcp_m": round(math.dist(now_obj["pos"][:3], tool_center(now_arm)), 3)}
    return {"arms": slipped} if slipped else None


TRUTH_TRIGGERS = {"truth_release_check": truth_release_check, "truth_carry_slip": truth_carry_slip}
