"""The ARX X5 actuator ledger: the last COMMANDED value of every actuator channel.

The one fact this module exists to protect (design §1.1): ``states[6]`` and
``states[13]`` of a RoboDojo observation are the native ``control_manager.prev_control``
*command*, preserved for policy parity — they are **not** a measurement. The
measurement lives in ``oeh_observation_metadata["measured_gripper_openings"]`` and on a
held object it reads the object's width (an alarm clock reads ~0.71 while the command is
0.0). Re-commanding the measurement therefore tells the fingers to rest on the object's
surface without squeezing, and every analytic transport drops the payload.

So, everywhere in this package:

* ``gripper_cmd`` comes from ``executed_action[6]`` / ``[13]`` and from nothing else;
* ``gripper_measured`` comes from ``observe()["measured_gripper_openings"]`` and from
  nothing else — :func:`eef_pose` raises rather than falling back to ``states``;
* ``holding(arm)`` is ``gripper_cmd < 0.5 and gripper_measured > 0.05``. Sourcing the
  second term from ``states`` would compare the command with itself and report
  ``False`` for every real grasp. :func:`commanded_state` exists to name that value
  explicitly, for provenance in result dicts, so that nobody reaches for ``states``
  by accident.

The ledger is **fail-closed**, which diverges from the RPent reference implementation's
fail-open ``_held_opening``: a primitive that needs a channel it does not own and finds
``None`` raises :class:`ArxLedgerUnknown` and executes nothing.

No scipy: the venv this package is tested in does not have it, so the quaternion
helpers below are hand-rolled numpy (contract §8). ``wxyz`` on the wire throughout.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: Arm order. Index ``i`` owns ``states[i * 7 : i * 7 + 7]`` of the 14-vector.
ARMS = ("left", "right")

#: Native ``all_robot_back_to_origin`` tolerances, per axis (not L2) and in degrees,
#: plus the open-gripper threshold the same predicate applies.
RETURN_TOLERANCE_M = 0.15
RETURN_TOLERANCE_DEG = 20.0
GRIPPER_OPEN_THRESHOLD = 0.8


class ArxLedgerUnknown(RuntimeError):
    """A primitive needs an actuator channel the ledger has never recorded.

    Fail-closed: nothing is executed. The channel is named in the message so the brain
    can see which one to establish (a ``arx_x5_vla_act`` chunk or a reset establishes
    both grippers).
    """


class ArxEpisodeTerminal(RuntimeError):
    """The native episode has terminated; no further control step will be accepted."""


# -- quaternion helpers (contract §8; wxyz, Hamilton product, no scipy) ----------------


def q_unit(q: Any) -> list[float]:
    """Unit-normalise a wxyz quaternion; reject a non-finite or near-zero one."""
    v = np.asarray(q, dtype=float).reshape(-1)
    if v.shape[0] != 4 or not np.isfinite(v).all():
        raise ValueError("quaternion_wxyz must be four finite numbers")
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("quaternion_wxyz must have a non-zero norm")
    return [float(x) for x in v / norm]


#: Historical name used by contract §8's prose for the same operation.
q_norm = q_unit


def q_conj(q: Any) -> list[float]:
    v = np.asarray(q, dtype=float).reshape(-1)
    if v.shape[0] != 4:
        raise ValueError("quaternion_wxyz must be four numbers")
    return [float(v[0]), float(-v[1]), float(-v[2]), float(-v[3])]


def q_mul(a: Any, b: Any) -> list[float]:
    """Hamilton product ``a * b`` in wxyz order."""
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    if x.shape[0] != 4 or y.shape[0] != 4:
        raise ValueError("quaternion_wxyz must be four numbers")
    aw, ax, ay, az = (float(v) for v in x)
    bw, bx, by, bz = (float(v) for v in y)
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def rotvec_to_q(v: Any) -> list[float]:
    """Rotation vector (axis * angle, radians) to a unit wxyz quaternion."""
    r = np.asarray(v, dtype=float).reshape(-1)
    if r.shape[0] != 3 or not np.isfinite(r).all():
        raise ValueError("drot_rotvec must be three finite radians")
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    axis = r / theta
    half = theta / 2.0
    s = math.sin(half)
    return [math.cos(half), float(axis[0] * s), float(axis[1] * s), float(axis[2] * s)]


def q_angle(a: Any, b: Any) -> float:
    """Relative rotation angle between two wxyz quaternions, in ``[0, pi]``."""
    rel = q_mul(a, q_conj(b))
    return float(2.0 * math.atan2(math.sqrt(rel[1] ** 2 + rel[2] ** 2 + rel[3] ** 2), abs(rel[0])))


# -- observation readers ---------------------------------------------------------------


def eef_pose(obs: Mapping[str, Any], arm: str) -> dict[str, Any]:
    """Pose of one arm's ``link6`` plus its **measured** gripper opening.

    ``gripper_opening`` here is ``measured_gripper_openings[arm]`` — never
    ``states[i * 7 + 6]``, which is the command. A missing key raises rather than
    falling back, so the mistake is loud at the first observation instead of silent
    for a whole episode (design §1.1).
    """
    if arm not in ARMS:
        raise ValueError("arm must be 'left' or 'right'")
    index = ARMS.index(arm)
    measured = obs.get("measured_gripper_openings") if isinstance(obs, Mapping) else None
    if not isinstance(measured, Mapping) or arm not in measured:
        raise ArxLedgerUnknown(
            "observation has no measured_gripper_openings."
            f"{arm}; states[{index * 7 + 6}] is the COMMAND and must not be substituted"
        )
    return {
        "position": [float(x) for x in np.asarray(obs["eef_positions"], dtype=float)[index]],
        "quaternion_wxyz": [
            float(x) for x in np.asarray(obs["eef_quaternions_wxyz"], dtype=float)[index]
        ],
        "gripper_opening": float(measured[arm]),
    }


def commanded_state(obs: Mapping[str, Any], arm: str) -> float:
    """``states[i * 7 + 6]``: the native gripper **command** echoed in the observation.

    Provenance only. Never feed this to :func:`holding` as the measurement — that is
    exactly the bug design §1.1 documents.
    """
    if arm not in ARMS:
        raise ValueError("arm must be 'left' or 'right'")
    index = ARMS.index(arm)
    return float(np.asarray(obs["states"], dtype=float).reshape(-1)[index * 7 + 6])


def holding(
    gripper_cmd: float | None,
    measured: float | None,
    *,
    closed_below: float = 0.5,
    contact_above: float = 0.05,
) -> bool | None:
    """Three-valued hold predicate. ``None`` means unknown, which rules read as deny.

    ``True`` requires a closing *command* and fingers that are still apart: on a real
    grasp that is ``0.0 < 0.5`` and ``0.71 > 0.05``. A closed command with fingers shut
    (``0.02``) is an empty grasp, not a hold.
    """
    if gripper_cmd is None or measured is None:
        return None
    try:
        cmd = float(gripper_cmd)
        meas = float(measured)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cmd) or not math.isfinite(meas):
        return None
    return bool(cmd < closed_below and meas > contact_above)


def pose_error(current: Mapping[str, Any], target: Mapping[str, Any]) -> tuple[float, float]:
    """``(translation metres, rotation radians)`` from ``current`` to ``target``."""
    dp = float(
        np.linalg.norm(
            np.asarray(target["position"], dtype=float)
            - np.asarray(current["position"], dtype=float)
        )
    )
    return dp, q_angle(target["quaternion_wxyz"], current["quaternion_wxyz"])


def arms_home(
    state: Mapping[str, Mapping[str, Any]] | None,
    start_poses: Mapping[str, Mapping[str, Any]] | None,
    *,
    max_axis_m: float = RETURN_TOLERANCE_M,
    rot_deg: float = RETURN_TOLERANCE_DEG,
) -> bool | None:
    """Are both arms back within the native ``all_robot_back_to_origin`` tolerance?

    Per-axis maximum, not L2 — that is what the native predicate applies, and an L2
    check would call an arm home that the scorer does not.
    """
    if not state or not start_poses:
        return None
    for arm in ARMS:
        current = state.get(arm)
        start = start_poses.get(arm)
        if not isinstance(current, Mapping) or not isinstance(start, Mapping):
            return None
        try:
            axis = np.abs(
                np.asarray(current["position"], dtype=float)
                - np.asarray(start["position"], dtype=float)
            )
            rotation = math.degrees(q_angle(current["quaternion_wxyz"], start["quaternion_wxyz"]))
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isfinite(axis).all() or not math.isfinite(rotation):
            return None
        if float(axis.max()) > max_axis_m or rotation > rot_deg:
            return False
    return True


def distance_to_start(
    current: Mapping[str, Any], start: Mapping[str, Any]
) -> dict[str, float]:
    """``{position_m, max_axis_m, rotation_deg}`` between one arm and its start pose."""
    dp, dr = pose_error(current, start)
    axis = np.abs(
        np.asarray(current["position"], dtype=float) - np.asarray(start["position"], dtype=float)
    )
    return {
        "position_m": float(dp),
        "max_axis_m": float(axis.max()),
        "rotation_deg": float(math.degrees(dr)),
    }


# -- the ledger ------------------------------------------------------------------------


class ArxLedger:
    """The last commanded opening per gripper, plus the episode's start poses.

    The **only** writer of ``gripper_cmd`` is :meth:`note`, and it reads
    ``executed_action`` — never an observation. Both channels are overwritten together
    because one executed row is a whole-vector snapshot of the commanded state.

    Design §3.2 also lists a ``q_hold`` 14-vector slot. It is deliberately **not**
    implemented here: arm pose holds are rebuilt per call from a fresh observation,
    which is the RPent behaviour that produced the verified successes. Storing a
    commanded ``q_hold`` would stop the hold tracking measured drift.
    """

    def __init__(self) -> None:
        self.gripper_cmd: dict[str, float | None] = {arm: None for arm in ARMS}
        self.start_poses: dict[str, dict[str, Any]] | None = None
        self.episode_id: str | None = None
        self.attempt: int = 0

    def note(self, rows: Sequence[Any] | None) -> None:
        """Record the gripper command of the LAST executed 14-vector in ``rows``.

        ``rows`` are step receipts. A row without an ``executed_action``, an empty
        sequence and a vector that is not 14 long are all no-ops: a ledger that is
        silently half-updated is worse than one that stays unknown.
        """
        if not rows:
            return
        for row in reversed(list(rows)):
            if not isinstance(row, Mapping):
                continue
            executed = row.get("executed_action")
            if executed is None:
                continue
            action = np.asarray(executed, np.float32).reshape(-1)
            if action.shape[0] != 14:
                return
            self.gripper_cmd = {
                "left": float(np.clip(action[6], 0.0, 1.0)),
                "right": float(np.clip(action[13], 0.0, 1.0)),
            }
            return

    def require(self, *arms: str) -> dict[str, float]:
        """Return the commanded opening of each named arm, or raise naming the channel."""
        wanted = arms or ARMS
        known: dict[str, float] = {}
        for arm in wanted:
            if arm not in ARMS:
                raise ValueError("arm must be 'left' or 'right'")
            value = self.gripper_cmd.get(arm)
            if value is None:
                raise ArxLedgerUnknown(
                    f"gripper_cmd.{arm} is unknown: run arx_x5_vla_act or arx_x5_reset "
                    "to establish the actuator ledger before an analytic hold"
                )
            known[arm] = float(value)
        return known

    def clear(self) -> None:
        """Forget both gripper commands and the start poses; keep episode id/attempt."""
        self.gripper_cmd = {arm: None for arm in ARMS}
        self.start_poses = None

    def establish(self, openings: Mapping[str, Any]) -> dict[str, float]:
        """Seed both gripper channels from a fresh post-reset observation.

        The second writer of ``gripper_cmd``, and the only one that does not read an
        executed action — because after a native episode reset no action has been
        executed yet, and ``arx_x5_reset`` is one of the two capabilities the contract
        (§2.2, design §3.2) says *establishes* the ledger rather than requiring it.

        ``clear()`` alone is not enough, and the difference is not cosmetic: with both
        channels left ``None`` every analytic primitive refuses
        (:class:`ArxLedgerUnknown`), ``arx_x5_wait`` and ``arx_x5_return_to_start`` —
        the two escape hatches the whole route depends on to get the arms home — refuse
        with them, and ``finish(status="success")`` refuses too, so the attempt gets no
        native score. The only other establisher is ``arx_x5_vla_act``, and a rejected
        chunk leaves the channels unset, so a run with no policy connected was
        permanently immobile after a reset. :meth:`require`'s message names both
        capabilities; this method is what makes the half about reset true.

        The value to seed is the native gripper **command** echoed in the reset
        observation (``states[i * 7 + 6]``, via :func:`commanded_state`). Right after a
        native reset that slot is ``control_manager.prev_control``, i.e. the command the
        simulator itself is holding — not a measurement of the fingers, so §2.1's
        correction is not violated by reading it here.
        """
        seeded: dict[str, float] = {}
        for arm in ARMS:
            value = float(openings[arm])
            if not math.isfinite(value):
                raise ValueError(f"gripper command for {arm} must be finite")
            seeded[arm] = float(np.clip(value, 0.0, 1.0))
        self.gripper_cmd = {arm: seeded[arm] for arm in ARMS}
        return dict(seeded)

    def snapshot(self) -> dict[str, Any]:
        """The ``ledger`` block carried by primitive results and by the world event."""
        return {
            "gripper_cmd": {arm: self.gripper_cmd.get(arm) for arm in ARMS},
            "start_poses": self.start_poses,
            "episode_id": self.episode_id,
            "attempt": int(self.attempt),
        }


# -- archive metadata (contract §5) -----------------------------------------------------


def archive_metadata_extra(
    *,
    exploration: bool,
    native_step_limit_task: int,
    native_step_limit_override: int | None,
    attempt: int,
) -> dict[str, Any]:
    """Extra ``EpisodeWriter`` metadata that marks an exploration budget override.

    A relaxed step budget is bootstrapping, never a citable number, so the archive
    says so in its own metadata rather than in a side file only (design §1.5).
    """
    if native_step_limit_override is not None:
        override = int(native_step_limit_override)
        if override < int(native_step_limit_task):
            raise ValueError("native_step_limit_override must not be below the task budget")
    else:
        override = None
    return {
        "mode": "exploration_only" if exploration else "evaluation",
        "native_step_limit_task": int(native_step_limit_task),
        "native_step_limit_override": override,
        "attempt": int(attempt),
        "training_eligible": False,
    }


def step_limit_override_record(
    task: str, native_step_limit: int, override: int | None
) -> dict[str, Any]:
    """The ``step_limit_override.json`` body written beside an exploration episode."""
    return {
        "task": str(task),
        "native_step_limit": int(native_step_limit),
        "override": None if override is None else int(override),
        "mode": "exploration_only",
        "note": "not a benchmark-valid episode budget",
    }
