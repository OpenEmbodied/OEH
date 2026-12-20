"""What answers ``api.locate`` on the host: review.rescue_skills.locate (L3/skill-merge.md). The worker only ever sees a reading.

A provider has ``begin(label, cameras, near, crops, frame)``, which takes the observation and says how many rows of holding still it needs,
and ``finish(frame)``, which returns (reading, record). A reading is what the perception line's Locator returns (d465a49a, pose_locate.py):
{"pos": [x, y, z], "yaw": [{"deg": d, "score": s}, {"deg": d, "score": s}] best first, "confidence": c, "views": n, "note": text}, None when it
sees nothing. A frame is what the host can see at that moment, as a dict; the stub reads its "truth", "eef" and "step".

``DevStub`` is skillsurface 827fe3ed's pushT/port/regression/locate_stub.py (sha256 9b612f27...), draw for draw: the truth plus noise and delay,
so it must not count as a result without the truth. Its __call__ is split at the hold, which the worker's api.locate now spends, and a reading
also carries ``note``. Same block pose and hand positions, same picture; another hand position gives another sample half the time, as the
perception line's readings of a block that had not moved do (pushT/README.md, 第六轮). A reading costs 5 rows and describes the frame before them.

``IndependentStub`` is the pack line's: every read drawn apart, at no rows. It reads the truth too.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from .rescue_skills import geom
from .sim_truth import tool_center

LABEL_PAD_PREFIX = "target_"
DELAY_ROWS = 5
OCCLUDED_M = 0.15  # the perception line's bucket: either TCP this close to the object
MOVED_M = 0.002
T_BIAS_M, T_BIAS_DEG = 0.0008, 0.3
T_READ_M, T_READ_DEG = 0.0010, 0.5
T_TAIL_M, T_TAIL_DEG, T_TAIL_P = 0.0048, 4.0, 0.25
PAD_M, PAD_DEG = 0.0014, 0.31
Z_BIAS_M = 0.0005
HAND_XY_MEDIAN_M, HAND_XY_LN = 0.011, 1.133  # median 11 mm, p90 47 mm
HAND_YAW_MEDIAN_DEG, HAND_YAW_LN = 14.0, 1.68  # median 14 degrees, p90 121
HIDDEN_NOTHING_P = 0.3  # with the hand in the way, sometimes nothing at all
NEW_SAMPLE_P = 0.5  # another hand position, another sample
EXCLUDE_MAX = 8  # api.locate's exclude places; the perception service's own limit (locate_service.EXCLUDE_MAX)


def _yaw(quat):
    return math.atan2(2 * (quat[0] * quat[3] + quat[1] * quat[2]), 1 - 2 * (quat[2] ** 2 + quat[3] ** 2))


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _seed(*parts):
    return zlib.crc32(":".join(str(p) for p in parts).encode())


class DevStub:
    def __init__(self, spec):
        self.noise_seed, self.case = spec.get("noise_seed", 0), spec.get("case", "")
        rng = np.random.RandomState(_seed("episode", self.noise_seed, self.case))
        self.t_bias = rng.normal(0.0, T_BIAS_M, 2)
        self.t_bias_yaw = math.radians(rng.normal(0.0, T_BIAS_DEG))
        turn = rng.uniform(0.0, 2 * math.pi)
        self.pad_bias = PAD_M * np.array([math.cos(turn), math.sin(turn)])
        self.pad_bias_yaw = math.radians(PAD_DEG) * rng.choice([-1.0, 1.0])
        self.z_bias = {"t": rng.normal(0.0, Z_BIAS_M), "pad": rng.normal(0.0, Z_BIAS_M)}
        self.first_along = spec.get("first_t_along_m", 0.0)
        self.asked = None

    @staticmethod
    def _frame(name, frame):
        entry = frame["truth"]["objects"][name]
        arms = {a: np.asarray(tool_center({"pos": now["position"], "quat": now["quaternion_wxyz"]})) for a, now in frame["eef"].items()}
        return np.asarray(entry["pos"], dtype=float), _yaw(entry["quat"]), arms

    def begin(self, label, cameras, near, crops, frame, exclude=None):
        """``cameras``, ``near`` and ``exclude`` change nothing here; ``crops`` needs images, which the stub has none of."""
        if crops:
            raise ValueError("the development stub of locate has no images to crop")
        self.asked = (label, self._frame(label, frame), frame["step"])
        return DELAY_ROWS

    def finish(self, frame):
        if self.asked is None:
            raise ValueError("locate: read before observe")
        (name, (pos, yaw, arms), step), self.asked = self.asked, None
        pad = name.startswith(LABEL_PAD_PREFIX)
        pos_after, _, arms_after = self._frame(name, frame)
        away = min(float(np.linalg.norm(arms[a] - pos)) for a in arms)
        moved = max(float(np.linalg.norm(pos_after - pos)), *(float(np.linalg.norm(arms_after[a] - arms[a])) for a in arms))
        key = (self.noise_seed, self.case, name, round(pos[0] * 1000), round(pos[1] * 1000), round(math.degrees(yaw) * 10))
        hands = tuple(int(v) for a in sorted(arms) for v in np.round(arms[a] * 100))
        view = hands if np.random.RandomState(_seed("view", *key, *hands)).uniform() < NEW_SAMPLE_P else ()
        rng = np.random.RandomState(_seed("read", *key, *view))
        hidden = away <= OCCLUDED_M
        if hidden:
            turn = rng.uniform(0.0, 2 * math.pi)
            size = HAND_XY_MEDIAN_M * math.exp(rng.normal(0.0, HAND_XY_LN))
            error = size * np.array([math.cos(turn), math.sin(turn)])
            error_yaw = math.radians(HAND_YAW_MEDIAN_DEG * math.exp(rng.normal(0.0, HAND_YAW_LN))) * rng.choice([-1.0, 1.0])
            confidence, views, margin = rng.uniform(0.1, 0.4), 1, rng.uniform(0.0, 0.03)
        else:
            if pad:
                error, error_yaw = self.pad_bias, self.pad_bias_yaw
            else:
                tail = rng.uniform() < T_TAIL_P
                local = self.t_bias + rng.normal(0.0, T_TAIL_M if tail else T_READ_M, 2)
                c, s = math.cos(yaw), math.sin(yaw)
                error = np.array([c * local[0] - s * local[1], s * local[0] + c * local[1]])
                error_yaw = self.t_bias_yaw + math.radians(rng.normal(0.0, T_TAIL_DEG if tail else T_READ_DEG))
            confidence, views, margin = rng.uniform(0.6, 0.95), int(rng.choice([2, 3])), rng.uniform(0.1, 0.4)
        injected = 0.0
        if not pad and self.first_along:
            injected, self.first_along = self.first_along, 0.0
            error = error + injected * np.array([math.cos(yaw), math.sin(yaw)])
        if moved > MOVED_M:
            confidence *= 0.5
        z = pos[2] + self.z_bias["pad" if pad else "t"]
        best = rng.uniform(0.7, 0.95)
        read_deg = math.degrees(yaw + error_yaw)
        solutions = [{"deg": float(read_deg), "score": float(best)}, {"deg": float(read_deg + 180.0), "score": float(best - margin)}]
        if hidden and rng.uniform() < 0.5:
            solutions.reverse()
            solutions[0]["score"], solutions[1]["score"] = solutions[1]["score"], solutions[0]["score"]
        nothing = hidden and rng.uniform() < HIDDEN_NOTHING_P
        record = {"label": name, "step": step, "arms_away_m": round(away, 4), "moved_m": round(moved, 4), "hidden": hidden, "confidence": round(float(confidence), 3),
                  "views": views, "nothing": nothing, "error_xy_m": round(float(np.linalg.norm(error)), 4), "error_yaw_deg": round(abs(math.degrees(error_yaw)), 2), "injected_m": injected}
        if nothing:
            return None, record
        parts = ["only 1 view fits", "hidden from the head camera"] if hidden else []
        if moved > MOVED_M:
            parts.append("moved during the observation")
        return {"pos": [float(pos[0] + error[0]), float(pos[1] + error[1]), float(z)], "yaw": solutions, "confidence": float(confidence), "views": views,
                "note": "; ".join(parts) or "clear"}, record


class IndependentStub:
    """skillsurface 069d1075's pack/port/verify/shim_obs2.py ``ObsSurface.locate``, draw for draw: the truth plus position +-10 mm per axis (``noise_m``), yaw +-5 degrees (``noise_deg``), front and
    back swapped with chance ``flip_p``, every read drawn apart, so reading again helps as it may not on a real locate. No rows, no hand or occlusion model, confidence
    always 0.9. An item's yaw is ``front_local[label]`` (else its x axis) in the world, the box's its y axis. ``cameras``, ``near`` change nothing; no crops."""

    def __init__(self, spec):
        self.noise = np.random.RandomState(spec.get("noise_seed", 0))
        self.flip_p, self.front_local = spec.get("flip_p", 0.1), dict(spec.get("front_local") or {})
        self.noise_m, self.noise_deg = float(spec.get("noise_m", 0.01)), float(spec.get("noise_deg", 5.0))  # pour: written only when it differs
        self.counts, self.asked = {}, None

    def begin(self, label, cameras, near, crops, frame, exclude=None):  # exclude changes nothing in the stub
        if crops:
            raise ValueError("the development stub of locate has no images to crop")
        self.asked = label
        return 0

    def finish(self, frame):
        if self.asked is None:
            raise ValueError("locate: read before observe")
        label, self.asked = self.asked, None
        entry = frame["truth"]["objects"].get(label)
        if not entry or entry.get("missing"):
            return None, {"label": label, "step": frame["step"], "nothing": True}
        rot = geom.rot(entry["quat"])
        axis = rot[:, 1] if label == "box" else rot @ np.asarray(self.front_local.get(label, [1.0, 0.0, 0.0]), dtype=float)
        true_yaw = math.degrees(math.atan2(axis[1], axis[0]))
        n = self.counts[label] = self.counts.get(label, 0) + 1
        err_yaw = float(self.noise.uniform(-self.noise_deg, self.noise_deg))
        err_pos = self.noise.uniform(-self.noise_m, self.noise_m, 3)
        flipped = float(self.noise.uniform()) < self.flip_p
        yaw = _wrap_deg(true_yaw + err_yaw)
        solutions = [{"deg": _wrap_deg(yaw + 180.0), "score": 0.8}, {"deg": yaw, "score": 0.6}] if flipped else [{"deg": yaw, "score": 0.8}, {"deg": _wrap_deg(yaw + 180.0), "score": 0.6}]
        record = {"label": label, "n": n, "step": frame["step"], "true_pos": [round(float(v), 4) for v in entry["pos"][:3]], "true_yaw": round(true_yaw, 1), "flipped": bool(flipped), "yaw_err": round(err_yaw, 1)}
        return {"pos": [float(v) for v in np.asarray(entry["pos"][:3], dtype=float) + err_pos], "yaw": solutions, "confidence": 0.9, "views": 2, "note": "clear"}, record


# what a service's reading may add, passed on when present: a list's items, the arrange locate's digit value and face
# (perception/arrange_locate.py; arrange 7aa6bd88); the hang locate's place, handle, body and hole geometry, pegs (perception/hang_locate.py).
# Never present in the other lines' readings: theirs pass as before. "instance" stays out: pose_locate readings carry it and the other lines'
# readings would change shape.
READING_MORE = ("items", "value", "face_up", "face_ambiguous", "values", "place", "handle", "axis", "r_body", "height", "hole_radial", "hole_z",
                "hooks", "arm", "outline", "scoring_hook", "maybe_hook",
                "toast",
                "store", "garment", "blocks", "other_boxes",
                "top", "kind", "lifted_m", "heights",
                "judge",
                "ttt",
                "seat")  # seat: fasten_screws round 2, seat_<colour>'s nut-over-bolt reading from the wrist camera (perception/fasten_wrist.py);  # ttt: play_tic_tac_toe's board, cells, rings and crosses (perception/ttt_locate.py); blocks, other_boxes: stack_blocks' blocks (perception/block_locate.py); garment: fold_clothes' sides, frame and first reading (perception/garment_locate.py); top..heights: pour_locate's labels; store: store_laptop's slot, held laptop and places (perception/store_locate.py); toast: make_toast's toaster, openings and held slice (perception/toast_locate.py); judge: pack's (only on a request with judge)


class PerceptionClient:
    """H-PT-g: the perception line's Locator behind ``api.locate``, over a Unix socket to oeh_policy.perception.locate_service.
    The host hands the current projected public observation (three RGB images, the EEF state) with the call; the truth in the
    frame is only recorded beside the reading, never sent. No delay rows: the skill holds still by its own actions before it
    asks. A service failure is a reading of None with the error in the record."""

    def __init__(self, spec):
        self.socket = spec["socket"]
        # the first look's label: push_T's pad unless the level names its own (pack: the box, which does not move until touched)
        self.prime_label = spec.get("prime_label", "target_t")
        self.asked = None
        self.primed = None  # the first look's record, attached to the next reading's record

    def prime(self, attempt, step, observation):
        """L3G-r1: the attempt's first look on the episode's first observation, with the arms away and the block apart from
        its pad. The service learns both colours there and keeps the pad's pose (the pad does not move). Without it the
        first look came when a program first asked, with the block on or beside the pad or under a hand, and learnt the
        wrong colours (4 of 5 episodes). Run off the event loop; a failure only leaves the first look to the first request."""
        from .perception import locate_service, review_locate
        params = {"attempt": attempt, "t": int(step), "label": self.prime_label, "cameras": None, "near": None, "crops": False}
        try:
            reading, detail = locate_service.locate(self.socket, params, review_locate.pack(observation))
            self.primed = {"step": int(step), "pad": None if reading is None else {k: reading.get(k) for k in ("pos", "confidence", "note")},
                           "flat_known": (detail or {}).get("flat_known")}
        except (OSError, ValueError, RuntimeError) as exc:
            self.primed = {"step": int(step), "error": f"{type(exc).__name__}: {exc}"[:300]}

    def begin(self, label, cameras, near, crops, frame, exclude=None, judge=False):
        """``exclude``: [x, y] places already read as other objects (pack, 2026-11-02); None sends the request as before.
        ``judge``: the service also asks Codex which way round the item lies (front_judge); False sends the request as before."""
        if crops:
            raise ValueError("the perception locate service returns no crops")
        self.asked = (label, cameras, near, frame["step"])
        self.exclude = None if not exclude else [[float(p[0]), float(p[1])] for p in exclude]
        self.judge = bool(judge)
        return 0

    def finish(self, frame):
        if self.asked is None:
            raise ValueError("locate: read before observe")
        (label, cameras, near, step), self.asked = self.asked, None
        observation = frame.get("observation")
        if observation is None:
            raise ValueError("locate: no observation to read")
        from .perception import locate_service, review_locate
        params = {"attempt": str(frame.get("attempt") or "episode"), "t": int(frame["step"]), "label": label, "cameras": cameras,
                  "near": None if near is None else [float(v) for v in near], "crops": False}
        if getattr(self, "exclude", None):
            params["exclude"], self.exclude = self.exclude, None
        if getattr(self, "judge", False):
            params["judge"], self.judge = True, False
        record = {"label": label, "step": step, "read_step": int(frame["step"]), "provider": "perception"}
        if "exclude" in params:
            record["exclude"] = params["exclude"]
        if self.primed is not None:
            record["primed"], self.primed = self.primed, False
        truth_entry = ((frame.get("truth") or {}).get("objects") or {}).get(label) or {}
        if truth_entry.get("pos") is not None:  # development label only: the true pose beside the reading, for calibration
            record["true_pos"] = [round(float(v), 4) for v in truth_entry["pos"][:3]]
            record["true_yaw"] = round(math.degrees(_yaw(truth_entry["quat"])), 1) if truth_entry.get("quat") else None
        try:
            reading, detail = locate_service.locate(self.socket, params, review_locate.pack(observation))
        except (OSError, ValueError, RuntimeError) as exc:
            record.update(error=f"{type(exc).__name__}: {exc}"[:300], nothing=True)
            return None, record
        record.update(detail=detail, nothing=reading is None)
        if reading is not None:
            record.update(confidence=reading.get("confidence"), views=reading.get("views"), note=reading.get("note"),
                          pos=reading.get("pos"), yaw=[s.get("deg") for s in reading.get("yaw") or []])
            if "judge" in reading:
                record["judge"] = {k: v for k, v in reading["judge"].items() if k != "failed"}
            if record.get("true_pos") is not None:
                record["error_xy_m"] = round(float(np.linalg.norm(np.asarray(reading["pos"][:2]) - np.asarray(record["true_pos"][:2]))), 4)
                if record.get("true_yaw") is not None and reading.get("yaw"):
                    record["error_yaw_deg"] = round(abs(_wrap_deg(reading["yaw"][0]["deg"] - record["true_yaw"])), 2)
            keep = {k: reading[k] for k in ("pos", "yaw", "confidence", "views", "note") + READING_MORE if k in reading}
            return keep, record
        return None, record


def prime_once(runtime, named_only=False):
    """At each packet's truth read: under the perception provider, the attempt's first observation goes to the service once,
    in a thread (runtime.py). Any other provider, or none: nothing. ``named_only`` (each packet without review.sim_truth): only
    a locate block that names its ``prime_label`` is primed there, so a level without one keeps today's behaviour."""
    if getattr(runtime, "rescue_locate_primed", False) or getattr(runtime, "observation", None) is None:
        return
    from . import rescue_skills
    skills = rescue_skills.config(runtime.cfg)
    spec = (skills or {}).get("locate") if skills else None
    if not spec or spec.get("provider") != "perception" or (named_only and "prime_label" not in spec):
        return
    runtime.rescue_locate_primed = True
    if getattr(runtime, "rescue_locator", None) is None:
        runtime.rescue_locator = make(spec)
    import copy
    import threading
    observation = {"vision": copy.deepcopy(runtime.observation["vision"]), "state": copy.deepcopy(runtime.observation["state"])}
    threading.Thread(target=runtime.rescue_locator.prime, args=(str(getattr(runtime, "output", "") or ""), runtime.gate.step, observation),
                     daemon=True).start()


def make(spec):
    """The provider ``review.rescue_skills.locate`` names, one per attempt."""
    if spec["provider"] == "dev_stub":
        return DevStub(spec)
    if spec["provider"] == "dev_stub_independent":
        return IndependentStub(spec)
    if spec["provider"] == "perception":
        return PerceptionClient(spec)
    raise ValueError(f"no locate provider {spec['provider']}")


def serve(provider, params, frame):
    """One skill_locate request: (reply, record of the reading, None until there is one). ValueError or KeyError refuses it."""
    if params.get("phase") == "read" and set(params) == {"phase"}:
        return provider.finish(frame)
    if params.get("phase") != "observe" or set(params) - {"exclude", "judge"} != {"phase", "label", "cameras", "near", "crops"}:
        raise ValueError("locate takes label, cameras, near, crops and optionally exclude, judge")
    if "judge" in params:
        if params["judge"] is not True or "exclude" in params or not isinstance(provider, PerceptionClient):
            raise ValueError("locate's judge is true, without exclude, and only for the perception provider")
        label, cameras, near, crops = params["label"], params["cameras"], params["near"], params["crops"]
        if not isinstance(label, str) or crops is not False:
            raise ValueError("locate takes a label, and crops false with judge")
        if cameras is not None and not (isinstance(cameras, list) and all(isinstance(c, str) for c in cameras)):
            raise ValueError("locate's cameras are a list of names")
        if near is not None and not (isinstance(near, list) and len(near) == 3 and all(type(v) in (int, float) for v in near)):
            raise ValueError("locate's near is [x, y, z]")
        return {"delay_rows": provider.begin(label, cameras, near, crops, frame, judge=True)}, None
    label, cameras, near, crops = params["label"], params["cameras"], params["near"], params["crops"]
    if not isinstance(label, str) or type(crops) is not bool:
        raise ValueError("locate takes a label, and crops true or false")
    if cameras is not None and not (isinstance(cameras, list) and all(isinstance(c, str) for c in cameras)):
        raise ValueError("locate's cameras are a list of names")
    if near is not None and not (isinstance(near, list) and len(near) == 3 and all(type(v) in (int, float) for v in near)):
        raise ValueError("locate's near is [x, y, z]")
    if "exclude" not in params:
        return {"delay_rows": provider.begin(label, cameras, near, crops, frame)}, None
    exclude = params["exclude"]
    if not (isinstance(exclude, list) and 1 <= len(exclude) <= EXCLUDE_MAX
            and all(isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) for v in p) for p in exclude)):
        raise ValueError(f"locate's exclude is 1 to {EXCLUDE_MAX} places [x, y]")
    return {"delay_rows": provider.begin(label, cameras, near, crops, frame, exclude=exclude)}, None
