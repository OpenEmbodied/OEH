"""The eight ARX X5 motion/control primitives over one :class:`GovernedExecutor`.

These are the analytic half of the technique that produced the first native
``organize_table`` successes: a frozen VLA grasps, and from the first depth-verified
lift onwards the transport, the release and the return are analytic, in carry mode,
with the actuator ledger keeping the squeeze alive. Three things are load-bearing and
none of them is prompt text:

* **the ledger** (:mod:`oeh_vla.arx_ledger`) — a primitive owns only the channels it
  explicitly changes; the rest are re-commanded from the last *command*. Fail-closed.
* **speed** — the paper's IK server bounds every update to 2 cm / 0.1 rad, which at
  25 Hz is an acceleration that throws a held object out of the fingers.
  ``speed < 1`` interpolates the server's joint proposal from the **measured** joints,
  and the two gripper channels pass through **unscaled** (a squeeze must stay a
  squeeze). The stall window widens by ``1 / speed``.
* **the finish hold** — a native score exists only once the episode terminates
  natively, so ``arx_x5_finish`` holds the pose until it does.

Executor invariants this module is written against (contract §7, all verified in
``executor.py``):

1. ``executor.observe(seq)`` is called in exactly one place, :meth:`_one_chunk`,
   immediately before a real chunk. It raises unless the executor is idle and ready and
   the sequence strictly increases, so a zero-step ``reached`` must not call it.
2. One row is one ``backend.step`` is one RPC. A 15-row chunk is 15 round trips;
   ``hold_block`` amortises ``observe``/chunk bookkeeping only. Deadlines are sized as
   ``rows * per_step_budget_s``.
3. Completion needs no stop; every interruption forces one. ``executor.cancel()`` is
   never used to end a normal primitive.
4. After a non-``completed`` status the executor is halted. :meth:`_rearm` is the only
   way back, and only ``wait`` / ``return_to_start`` / ``finish`` use it — the arms must
   still be able to get home. ``move_*`` / ``set_gripper`` / ``vla_act`` fail loudly.
5. ``on_step`` observers must be ``async def``.
6. The ``clock`` handed here must be the same callable the executor was built with.
7. ``chunk_seq`` is one counter for the whole episode.
8. Every number crossing into an action row, a target, a residual or a result dict is a
   plain Python ``float``/``int`` — ``contracts.finite`` is an exact type check.
9. ``ActionSpace.validate_actions`` checks *all* rows, so ``vla_act`` passes only the
   prefix it intends to execute.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any, Awaitable, Callable, Protocol

import numpy as np

from .arx_ledger import (
    ARMS,
    GRIPPER_OPEN_THRESHOLD,
    RETURN_TOLERANCE_DEG,
    RETURN_TOLERANCE_M,
    ArxEpisodeTerminal,
    ArxLedger,
    ArxLedgerUnknown,
    arms_home,
    commanded_state,
    distance_to_start,
    eef_pose,
    holding,
    pose_error,
    q_mul,
    q_unit,
    rotvec_to_q,
)
from .contracts import ActionChunk, ContractError
from .executor import ExecutionResult, GovernedExecutor

#: One inference of the frozen policy yields this many rows.
VLA_HORIZON = 50


class WorkingRangeError(RuntimeError):
    """The bounded IK solver cannot step from this posture (arm folded at its range).

    The episode is **not** poisoned: ``eef_joint_target`` is a pure query and mutated
    nothing. Recovery is to move back toward the episode-start pose, which a short
    ``arx_x5_vla_act`` chunk does reliably. A servo makes exactly one attempt and stops.
    """


class ArxBackend(Protocol):
    """Contract §6. One simulator session; the executor is its sole command owner."""

    episode_id: str
    step_id: int

    async def step(self, action: Sequence[float]) -> Mapping[str, Any]: ...

    async def stop(self) -> Any: ...

    async def resume(self) -> None: ...

    def eef_joint_target(self, targets: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def observe(self, *, rgbd: bool = False) -> Mapping[str, Any]: ...

    def status(self) -> Mapping[str, Any]: ...

    def finish(self, reason: str) -> Mapping[str, Any]: ...

    def outcome(self) -> Mapping[str, Any] | None: ...


class ArxPolicy(Protocol):
    """The frozen VLA. ``infer`` is synchronous and runs under ``asyncio.to_thread``.

    Returns ``(actions, info)`` where ``actions`` is ``(50, 14)`` finite and ``info`` is
    either the inference wall time in seconds or a mapping carrying ``inference_s``.
    """

    def infer(self, observation: Mapping[str, Any], prompt: str | None) -> tuple[Any, Any]: ...


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _bounded(value: Any, name: str, low: float, high: float) -> float:
    result = _finite_number(value, name)
    if not low <= result <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return result


def _bounded_int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if not low <= result <= high:
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return result


def _arm_spec(value: Any, name: str) -> Mapping[str, Any] | None:
    """An arm argument is a mapping or absent. ``null`` never reaches a body.

    The kernel refuses ``{"left": null}`` at the vocabulary stage (contract §1.1: the
    sub-schema declares ``properties``, so ``is_object_schema`` holds and ``null`` fails
    ``value.as_object()``), so this check is for direct callers and for clarity.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object of target fields, not {type(value).__name__}")
    return value


class ArxPrimitives:
    """One episode's worth of primitives. Not safe to drive from two tasks at once."""

    def __init__(
        self,
        backend: ArxBackend,
        executor: GovernedExecutor,
        *,
        model_id: str,
        episode_id: str,
        exploration: bool = False,
        policy: ArxPolicy | None = None,
        writer: Any | None = None,
        relaunch: Callable[[], Awaitable[tuple[Any, Any, str]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        per_step_budget_s: float = 20.0,
        hold_block: int = 15,
        finish_wait_s: float = 900.0,
    ) -> None:
        self.backend = backend
        self.executor = executor
        self.model_id = model_id
        self.exploration = bool(exploration)
        self.policy = policy
        self.writer = writer
        self.relaunch = relaunch
        #: MUST be the callable the executor was constructed with (contract §7.6).
        self.clock = clock
        self.per_step_budget_s = float(per_step_budget_s)
        self.hold_block = int(hold_block)
        self.finish_wait_s = float(finish_wait_s)

        self.ledger = ArxLedger()
        self.ledger.episode_id = episode_id
        self.obs: dict[str, Any] | None = None
        #: Monotonic for the whole episode (contract §7.7); reset only by ``reset``.
        self.chunk_seq = 0
        self.counters = {"vla_calls": 0, "vla_steps": 0, "analytic_steps": 0, "primitives": 0}
        self.native_terminal = False
        self.finish_result: dict[str, Any] | None = None
        #: The last contract §1.2 finish dict. Rewritten by :meth:`join_finish_hold`
        #: when a detached hold finally reaches native termination.
        self.finish_result_dict: dict[str, Any] | None = None
        #: Set by the plugin for the duration of one capability body.
        self.cancelled: asyncio.Event | None = None
        self.heartbeat: Callable[[], None] | None = None
        self._held_steps = 0
        #: A finish hold that outlived ``finish_wait_s`` and is still running. It has no
        #: lease any more (the execution that asked for it is over), so the only thing
        #: that can end it is native termination, its own 5000-step cap, or
        #: :meth:`join_finish_hold` / :meth:`close`.
        self._finish_hold_task: asyncio.Task[int] | None = None
        self._finish_pending: dict[str, Any] | None = None

    # -- observation and episode facts --------------------------------------------------

    def observe(self, rgbd: bool = False) -> dict[str, Any]:
        """Refresh the cached observation. Never steps the simulator."""
        self.obs = dict(self.backend.observe(rgbd=rgbd))
        return self.obs

    def _require_obs(self) -> dict[str, Any]:
        if self.obs is None:
            return self.observe()
        return self.obs

    def status(self) -> dict[str, Any]:
        return dict(self.backend.status())

    def capture_start_poses(self) -> dict[str, dict[str, Any]]:
        obs = self._require_obs()
        self.ledger.start_poses = {arm: eef_pose(obs, arm) for arm in ARMS}
        return self.ledger.start_poses

    def eef_state(self) -> dict[str, dict[str, Any]]:
        obs = self._require_obs()
        return {arm: eef_pose(obs, arm) for arm in ARMS}

    def measured_openings(self) -> dict[str, float]:
        obs = self._require_obs()
        measured = obs.get("measured_gripper_openings")
        if not isinstance(measured, Mapping):
            raise ArxLedgerUnknown("observation has no measured_gripper_openings")
        return {arm: float(measured[arm]) for arm in ARMS}

    def ledger_payload(
        self,
        *,
        primitive: str | None = None,
        outcome: str | None = None,
        stop_reason: str | None = None,
        executed_steps: int = 0,
    ) -> dict[str, Any]:
        """The contract §4.1 payload minus ``schema`` / ``seq`` / ``registration``.

        This same object is the ``ledger`` block of every primitive result. Every value
        is JSON-clean: plain ``float``/``int``/``bool``/``None``, never a numpy scalar.
        """
        status = self.status()
        obs = self.obs
        measured: dict[str, float | None] = {arm: None for arm in ARMS}
        eef: dict[str, Any] = {}
        home: bool | None = None
        if obs is not None:
            try:
                measured = {k: float(v) for k, v in self.measured_openings().items()}
                poses = self.eef_state()
                eef = {
                    arm: {
                        "position": [float(x) for x in poses[arm]["position"]],
                        "quaternion_wxyz": [float(x) for x in poses[arm]["quaternion_wxyz"]],
                    }
                    for arm in ARMS
                }
                home = arms_home(poses, self.ledger.start_poses)
            except (ArxLedgerUnknown, KeyError, TypeError, ValueError):
                measured = {arm: None for arm in ARMS}
                eef = {}
        cmd = {arm: self.ledger.gripper_cmd.get(arm) for arm in ARMS}
        terminal = bool(
            self.native_terminal or status.get("terminated") or status.get("truncated")
        )
        return {
            "episode_id": str(self.ledger.episode_id),
            "primitive": primitive,
            "outcome": outcome,
            "stop_reason": stop_reason,
            "executed_steps": int(executed_steps),
            "gripper_cmd": {a: (None if cmd[a] is None else float(cmd[a])) for a in ARMS},
            "gripper_measured": {a: measured.get(a) for a in ARMS},
            "holding": {a: holding(cmd[a], measured.get(a)) for a in ARMS},
            "native_step": int(status.get("step_id", 0)),
            "native_step_limit": int(status.get("max_episode_steps", 0)),
            "native_steps_remaining": int(status.get("remaining_steps", 0)),
            "native_terminal": terminal,
            "native_success": bool(status.get("native_success", False)),
            "arms_home": home,
            "eef": eef,
        }

    # -- executor plumbing ---------------------------------------------------------------

    async def _rearm(self) -> bool:
        """Re-arm a halted executor without relaunching the simulator (contract §7.4).

        ``executor.reset`` (stop-ack, ``_ready``, sequence counters) then
        ``backend.resume`` (``oeh_resume`` with the last stop generation) then a fresh
        observation. A negative stop ack latches the executor permanently; that comes
        back as ``False`` and the caller reports ``stop_reason: "executor_halted"``
        rather than raising, because these callers are the escape hatch.
        """
        if self.native_terminal:
            return False
        if self.executor.ready:
            return True
        try:
            await self.executor.reset(str(self.ledger.episode_id))
        except ContractError as error:
            if error.code in ("stop_unacknowledged", "superseded"):
                return False
            raise
        await self.backend.resume()
        self.observe()
        return True

    async def _one_chunk(
        self,
        rows: Sequence[Any],
        *,
        tag: str,
        collect: Callable[[int, Any, Any], Awaitable[None]] | None,
    ) -> ExecutionResult:
        """Build and run exactly one chunk. The only caller of ``executor.observe``."""
        self.executor.observe(int(self.backend.step_id))
        actions = tuple(tuple(float(v) for v in np.asarray(row).reshape(-1)) for row in rows)
        chunk = ActionChunk(
            str(self.ledger.episode_id),
            int(self.executor.epoch),
            int(self.backend.step_id),
            int(self.chunk_seq),
            self.executor.action_space.action_space_id,
            self.model_id,
            float(self.clock()) + len(actions) * self.per_step_budget_s,
            actions,
            len(actions),
        )
        self.chunk_seq += 1
        result = await self.executor.execute(
            chunk, cancelled=self.cancelled, heartbeat=self.heartbeat, on_step=collect
        )
        if result.status == "terminal":
            self.native_terminal = True
        return result

    @staticmethod
    def _collector(sink: list[Any]) -> Callable[[int, Any, Any], Awaitable[None]]:
        async def collect(index: int, row: Any, receipt: Any) -> None:  # noqa: ARG001
            sink.append(receipt)

        return collect

    def _record(self, primitive: str, payload: Mapping[str, Any]) -> None:
        """One trajectory event per primitive — never one per step (~70/episode)."""
        if self.writer is None:
            return
        self.writer.append_event(
            event_type="primitive_result",
            payload={"primitive": primitive, **dict(payload)},
            timestamp_ns=time.time_ns(),
        )

    # -- targets --------------------------------------------------------------------------

    def _hold_target(self, arm: str, opening: float | None = None) -> dict[str, Any]:
        """Re-command this arm's current pose and its LAST COMMANDED opening.

        Fail-closed: with no ledger entry this raises instead of falling back to the
        measurement. The RPent reference fell back, which is exactly how a held object's
        width became the command and the squeeze was released mid-transport.
        """
        pose = eef_pose(self._require_obs(), arm)
        value = self.ledger.require(arm)[arm] if opening is None else _finite_number(opening, "gripper")
        value = float(np.clip(value, 0.0, 1.0))
        return {
            "position": [float(x) for x in pose["position"]],
            "quaternion_wxyz": [float(x) for x in pose["quaternion_wxyz"]],
            "gripper_closed": bool(value < 0.5),
            "gripper_opening": value,
        }

    def _absolute_target(
        self, spec: Mapping[str, Any], current: Mapping[str, Any], arm: str
    ) -> dict[str, Any]:
        position = spec.get("position")
        if position is None:
            position = [float(x) for x in current["position"]]
        else:
            values = np.asarray(position, dtype=float).reshape(-1)
            if values.shape[0] != 3 or not np.isfinite(values).all():
                raise ValueError("position must be 3 finite metres in the environment-origin frame")
            position = [float(x) for x in values]
        quaternion = spec.get("quaternion_wxyz")
        quaternion = (
            [float(x) for x in current["quaternion_wxyz"]]
            if quaternion is None
            else q_unit(quaternion)
        )
        opening = spec.get("gripper")
        if opening is None:
            opening = self.ledger.require(arm)[arm]
        opening = float(np.clip(_finite_number(opening, "gripper"), 0.0, 1.0))
        return {
            "position": position,
            "quaternion_wxyz": quaternion,
            "gripper_closed": bool(opening < 0.5),
            "gripper_opening": opening,
        }

    def _relative_target(
        self, spec: Mapping[str, Any], current: Mapping[str, Any], arm: str
    ) -> dict[str, Any]:
        delta = [_finite_number(spec.get(k, 0.0), k) for k in ("dx", "dy", "dz")]
        position = (np.asarray(current["position"], dtype=float) + np.asarray(delta)).tolist()
        quaternion = [float(x) for x in current["quaternion_wxyz"]]
        rotvec = spec.get("drot_rotvec")
        if rotvec is not None:
            # World/environment frame: the offset pre-multiplies the current attitude.
            quaternion = q_unit(q_mul(rotvec_to_q(rotvec), quaternion))
        yaw = spec.get("dyaw_deg")
        if yaw is not None:
            radians = np.radians(_finite_number(yaw, "dyaw_deg"))
            quaternion = q_unit(q_mul(rotvec_to_q([0.0, 0.0, float(radians)]), quaternion))
        return self._absolute_target(
            {
                "position": position,
                "quaternion_wxyz": quaternion,
                "gripper": spec.get("gripper"),
            },
            current,
            arm,
        )

    def _targets_for(
        self, specs: Mapping[str, Any], build: str
    ) -> dict[str, dict[str, Any]]:
        obs = self._require_obs()
        targets: dict[str, dict[str, Any]] = {}
        for arm in ARMS:
            current = eef_pose(obs, arm)
            spec = specs.get(arm)
            if spec is None:
                targets[arm] = self._hold_target(arm)
            elif build == "absolute":
                targets[arm] = self._absolute_target(spec, current, arm)
            else:
                targets[arm] = self._relative_target(spec, current, arm)
        return targets

    # -- the servo ------------------------------------------------------------------------

    async def _servo(
        self,
        targets: Mapping[str, Mapping[str, Any]],
        *,
        max_steps: int,
        tolerance_m: float,
        tolerance_rad: float,
        stall_steps: int = 8,
        tag: str,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        """Bounded IK steps toward fixed targets until reached, stalled, or out of budget.

        ``speed < 1`` interpolates the server's proposal from the **measured** joints of
        the previous receipt, which makes it a velocity limit rather than a drifting
        offset, and passes channels 6/13 through unscaled.
        """
        speed = float(np.clip(_finite_number(speed, "speed"), 0.1, 1.0))
        obs = self._require_obs()
        q_now = np.asarray(obs["states"], np.float32).reshape(-1)
        executed = 0
        best: float | None = None
        no_progress = 0
        diagnostics: Mapping[str, Any] | None = None
        stop_reason = "max_steps"
        hint: str | None = None
        trace: list[dict[str, Any]] = []
        stall_window = max(int(stall_steps), int(round(stall_steps / speed)))

        for _ in range(int(max_steps)):
            if self.native_terminal:
                stop_reason = "episode_terminal"
                break
            try:
                proposal = self.backend.eef_joint_target(targets)
            except WorkingRangeError as error:
                # One attempt only. Nothing was mutated; the episode is still alive.
                stop_reason = "working_range"
                hint = str(error)
                break
            diagnostics = proposal["diagnostics"]
            errors = {
                arm: (
                    float(diagnostics[arm]["target_position_error_m"]),
                    float(diagnostics[arm]["target_rotation_error_rad"]),
                )
                for arm in ARMS
            }
            worst = max(max(e[0] / tolerance_m, e[1] / tolerance_rad) for e in errors.values())
            if worst <= 1.0:
                # A zero-step `reached` is legal and must NOT publish an observation:
                # `executor.observe` would then refuse the next primitive's sequence.
                stop_reason = "reached"
                break
            score = sum(e[0] for e in errors.values()) + 0.1 * sum(e[1] for e in errors.values())
            if best is None or score < best - 5e-4:
                best, no_progress = score, 0
            else:
                no_progress += 1
                if no_progress >= stall_window:
                    stop_reason = "stalled"
                    break
            action = np.asarray(proposal["action"], np.float32).reshape(-1)
            if speed < 1.0 and q_now is not None and q_now.shape == action.shape:
                full = action
                action = q_now + (action - q_now) * speed
                # A squeeze must stay a squeeze: gripper commands are not velocities.
                action[[6, 13]] = full[[6, 13]]
            collected: list[Any] = []
            result = await self._one_chunk([action], tag=tag, collect=self._collector(collected))
            executed += int(result.executed_steps)
            self.ledger.note(collected)
            if collected:
                receipt = collected[-1]
                states = (receipt.get("obs") or {}).get("states") if isinstance(receipt, Mapping) else None
                if states is not None:
                    q_now = np.asarray(states, np.float32).reshape(-1)
                trace.append(
                    {
                        "step_id": int(receipt.get("step_id", 0)) if isinstance(receipt, Mapping) else 0,
                        "errors": {a: [round(v, 4) for v in e] for a, e in errors.items()},
                        "near_limit": [
                            [int(j) for j in diagnostics[a].get("joints_near_limit", [])] for a in ARMS
                        ],
                    }
                )
            if result.status != "completed":
                stop_reason = "episode_terminal" if result.status == "terminal" else "executor_halted"
                break

        self.counters["analytic_steps"] += executed
        self.observe()
        final = self.eef_state()
        residual = {}
        for arm in ARMS:
            dp, dr = pose_error(final[arm], targets[arm])
            residual[arm] = {
                "position_m": float(dp),
                "rotation_rad": float(dr),
                "gripper_opening": float(final[arm]["gripper_opening"]),
            }
        success = stop_reason in ("reached", "episode_terminal")
        result_dict: dict[str, Any] = {
            "success": bool(success),
            "executed_steps": int(executed),
            "stop_reason": stop_reason,
            "speed": float(speed),
            "residual": residual,
            "targets": {arm: dict(targets[arm]) for arm in ARMS},
            "remaining_steps": int(self.status().get("remaining_steps", 0)),
        }
        if diagnostics is not None:
            result_dict["ik"] = {
                arm: {
                    "joints_near_limit": [int(j) for j in diagnostics[arm].get("joints_near_limit", [])],
                    "joints_frozen_at_limit": [
                        int(j) for j in diagnostics[arm].get("joints_frozen_at_limit", [])
                    ],
                    "joint_limit_margin_rad": float(diagnostics[arm].get("joint_limit_margin_rad", 0.0)),
                }
                for arm in ARMS
            }
        if stop_reason == "stalled":
            result_dict["hint"] = (
                "EEF stopped converging: the target may be unreachable (low z near the base, "
                "joint working range, self-collision). Lift or move back toward the start pose, "
                "or change the approach."
            )
        if stop_reason == "working_range":
            result_dict["success"] = False
            result_dict["hint"] = hint or "the arm is outside the solver's working range"
        result_dict["ledger"] = self.ledger_payload(
            primitive=tag,
            outcome="ok" if result_dict["success"] else "stopped",
            stop_reason=stop_reason,
            executed_steps=executed,
        )
        self._record(tag, {"trace": trace, **{k: v for k, v in result_dict.items() if k != "targets"}})
        return result_dict

    # -- primitives -----------------------------------------------------------------------

    async def move_eef(
        self,
        *,
        left: Any = None,
        right: Any = None,
        speed: float = 1.0,
        max_steps: int = 40,
        tolerance_m: float = 0.006,
        tolerance_rad: float = 0.06,
    ) -> dict[str, Any]:
        """Servo one or both arms to absolute ``link6`` poses; an omitted arm holds."""
        specs = {"left": _arm_spec(left, "left"), "right": _arm_spec(right, "right")}
        if specs["left"] is None and specs["right"] is None:
            raise ValueError("give a target for left and/or right")
        speed = _bounded(speed, "speed", 0.1, 1.0)
        max_steps = _bounded_int(max_steps, "max_steps", 1, 200)
        tolerance_m = _bounded(tolerance_m, "tolerance_m", 0.001, 0.2)
        tolerance_rad = _bounded(tolerance_rad, "tolerance_rad", 0.005, 1.0)
        self.ledger.require(*ARMS)
        self.observe()
        targets = self._targets_for(specs, "absolute")
        result = await self._servo(
            targets,
            max_steps=max_steps,
            tolerance_m=tolerance_m,
            tolerance_rad=tolerance_rad,
            tag="move_eef",
            speed=speed,
        )
        self.counters["primitives"] += 1
        return result

    async def move_relative(
        self,
        *,
        left: Any = None,
        right: Any = None,
        speed: float = 1.0,
        max_steps: int = 30,
        tolerance_m: float = 0.006,
        tolerance_rad: float = 0.06,
    ) -> dict[str, Any]:
        """Servo by a world-frame offset; ``drot_rotvec`` then ``dyaw_deg``, both premultiplied."""
        specs = {"left": _arm_spec(left, "left"), "right": _arm_spec(right, "right")}
        if specs["left"] is None and specs["right"] is None:
            raise ValueError("give an offset for left and/or right")
        speed = _bounded(speed, "speed", 0.1, 1.0)
        max_steps = _bounded_int(max_steps, "max_steps", 1, 200)
        tolerance_m = _bounded(tolerance_m, "tolerance_m", 0.001, 0.2)
        tolerance_rad = _bounded(tolerance_rad, "tolerance_rad", 0.005, 1.0)
        self.ledger.require(*ARMS)
        self.observe()
        targets = self._targets_for(specs, "relative")
        result = await self._servo(
            targets,
            max_steps=max_steps,
            tolerance_m=tolerance_m,
            tolerance_rad=tolerance_rad,
            tag="move_relative",
            speed=speed,
        )
        self.counters["primitives"] += 1
        return result

    async def set_gripper(self, *, arm: str, opening: float, steps: int = 8) -> dict[str, Any]:
        """Ramp one gripper command from the LEDGER value to ``opening``.

        The ramp origin is the last command, not the measurement: on a held object the
        measurement is the object's width, so ramping from it would start the ramp
        already open.
        """
        if arm not in ARMS:
            raise ValueError("arm must be 'left' or 'right'")
        target_opening = _bounded(opening, "opening", 0.0, 1.0)
        steps = _bounded_int(steps, "steps", 1, 40)
        other = "right" if arm == "left" else "left"
        origin = self.ledger.require(arm, other)[arm]
        self.observe()
        executed = 0
        stop_reason = "completed"
        for k in range(1, steps + 1):
            if self.native_terminal:
                stop_reason = "episode_terminal"
                break
            value = origin + (target_opening - origin) * k / steps
            targets = {
                a: self._hold_target(a, opening=value if a == arm else None) for a in ARMS
            }
            try:
                proposal = self.backend.eef_joint_target(targets)
            except WorkingRangeError:
                # RPent reported `completed` here, which made a failed release look
                # like a release. It is a stop, and the brain has to see it.
                stop_reason = "working_range"
                break
            collected: list[Any] = []
            result = await self._one_chunk(
                [proposal["action"]], tag="set_gripper", collect=self._collector(collected)
            )
            executed += int(result.executed_steps)
            self.ledger.note(collected)
            if result.status != "completed":
                stop_reason = "episode_terminal" if result.status == "terminal" else "executor_halted"
                break
        self.counters["analytic_steps"] += executed
        self.counters["primitives"] += 1
        self.observe()
        commanded = self.ledger.gripper_cmd.get(arm)
        result_dict = {
            "success": stop_reason in ("completed", "episode_terminal"),
            "arm": arm,
            "executed_steps": int(executed),
            "requested_opening": float(target_opening),
            "commanded_opening": None if commanded is None else float(commanded),
            "measured_opening": float(self.measured_openings()[arm]),
            "stop_reason": stop_reason,
            "remaining_steps": int(self.status().get("remaining_steps", 0)),
            "note": (
                "commanded_opening is what the fingers are told to reach and is what later "
                "analytic holds keep commanding; measured_opening on a held object is the "
                "object's width. Verify the hold from the wrist image, not from these numbers."
            ),
        }
        result_dict["ledger"] = self.ledger_payload(
            primitive="arx_x5_set_gripper",
            outcome="ok" if result_dict["success"] else "stopped",
            stop_reason=stop_reason,
            executed_steps=executed,
        )
        self._record("arx_x5_set_gripper", {k: v for k, v in result_dict.items() if k != "note"})
        return result_dict

    async def wait(self, *, steps: int = 10) -> dict[str, Any]:
        """Hold both arms still so objects settle and the native success checks run."""
        steps = _bounded_int(steps, "steps", 1, 60)
        armed = await self._rearm()
        if self.native_terminal:
            # `rule-step-reserve` exempts this capability so the arms can still get
            # home, so the body is what refuses motion after native termination
            # (contract §4.3 — no distiller drives an FSM edge for this).
            raise ArxEpisodeTerminal(
                "the native episode has terminated; no further control step is accepted"
            )
        if not armed:
            return self._halted_result("arx_x5_wait", {"native_success": False})
        self.ledger.require(*ARMS)
        self.observe()
        targets = {a: self._hold_target(a) for a in ARMS}
        executed = 0
        stop_reason = "completed"
        for _ in range(steps):
            if self.native_terminal:
                stop_reason = "episode_terminal"
                break
            try:
                proposal = self.backend.eef_joint_target(targets)
            except WorkingRangeError:
                stop_reason = "working_range"
                break
            collected: list[Any] = []
            result = await self._one_chunk(
                [proposal["action"]], tag="wait", collect=self._collector(collected)
            )
            executed += int(result.executed_steps)
            self.ledger.note(collected)
            if result.status != "completed":
                stop_reason = "episode_terminal" if result.status == "terminal" else "executor_halted"
                break
        self.counters["analytic_steps"] += executed
        self.counters["primitives"] += 1
        self.observe()
        status = self.status()
        result_dict = {
            "success": stop_reason in ("completed", "episode_terminal"),
            "executed_steps": int(executed),
            "stop_reason": stop_reason,
            "native_success": bool(status.get("native_success", False)),
            "remaining_steps": int(status.get("remaining_steps", 0)),
        }
        result_dict["ledger"] = self.ledger_payload(
            primitive="arx_x5_wait",
            outcome="ok" if result_dict["success"] else "stopped",
            stop_reason=stop_reason,
            executed_steps=executed,
        )
        self._record("arx_x5_wait", result_dict)
        return result_dict

    def _halted_result(self, primitive: str, extra: Mapping[str, Any]) -> dict[str, Any]:
        """A permanently latched executor is reported, not raised — see contract §7.4."""
        payload = {
            "success": False,
            "executed_steps": 0,
            "stop_reason": "executor_halted",
            "remaining_steps": int(self.status().get("remaining_steps", 0)),
            **dict(extra),
        }
        payload["ledger"] = self.ledger_payload(
            primitive=primitive, outcome="stopped", stop_reason="executor_halted", executed_steps=0
        )
        return payload

    async def return_to_start(
        self,
        *,
        arms: Sequence[str] | None = None,
        lift_m: float = 0.05,
        max_steps: int = 150,
        open_grippers: bool = True,
    ) -> dict[str, Any]:
        """Open the grippers, lift, then servo the arms back to their start poses.

        The settle ``wait(8)`` is deliberately **outside** the ``max_steps`` budget: it
        is the native success check's settling window, not travel.
        """
        selected = list(ARMS if arms is None else arms)
        if not selected or any(arm not in ARMS for arm in selected):
            raise ValueError("arms must be a non-empty subset of ['left', 'right']")
        lift_m = _bounded(lift_m, "lift_m", 0.0, 0.5)
        max_steps = _bounded_int(max_steps, "max_steps", 1, 400)
        if not isinstance(open_grippers, bool):
            raise ValueError("open_grippers must be a boolean")
        armed = await self._rearm()
        if self.native_terminal:
            raise ArxEpisodeTerminal(
                "the native episode has terminated; no further control step is accepted"
            )
        if not armed:
            return self._halted_result(
                "arx_x5_return_to_start",
                {
                    "within_native_tolerance": {arm: False for arm in ARMS},
                    "distance_to_start": {},
                    "phases": {},
                    "native_success": False,
                },
            )
        self.ledger.require(*ARMS)
        if not self.ledger.start_poses:
            raise RuntimeError("start poses unknown (episode not started)")

        phases: dict[str, Any] = {}
        budget = int(max_steps)
        if open_grippers:
            for arm in selected:
                opened = await self.set_gripper(arm=arm, opening=1.0, steps=6)
                budget -= int(opened["executed_steps"])
                phases[f"open_{arm}"] = int(opened["executed_steps"])
        if lift_m > 0 and budget > 0 and not self.native_terminal:
            self.observe()
            targets = {
                a: self._hold_target(a, opening=1.0 if (open_grippers and a in selected) else None)
                for a in ARMS
            }
            for arm in selected:
                lifted = list(targets[arm]["position"])
                lifted[2] = max(
                    lifted[2] + float(lift_m), float(self.ledger.start_poses[arm]["position"][2])
                )
                targets[arm]["position"] = [float(x) for x in lifted]
            lift = await self._servo(
                targets,
                max_steps=min(budget, 40),
                tolerance_m=0.01,
                tolerance_rad=0.2,
                tag="return_lift",
            )
            budget -= int(lift["executed_steps"])
            phases["lift"] = lift
        if budget > 0 and not self.native_terminal:
            self.observe()
            targets = {
                a: self._hold_target(a, opening=1.0 if (open_grippers and a in selected) else None)
                for a in ARMS
            }
            for arm in selected:
                targets[arm]["position"] = [
                    float(x) for x in self.ledger.start_poses[arm]["position"]
                ]
                targets[arm]["quaternion_wxyz"] = [
                    float(x) for x in self.ledger.start_poses[arm]["quaternion_wxyz"]
                ]
            back = await self._servo(
                targets,
                max_steps=budget,
                tolerance_m=0.01,
                tolerance_rad=0.08,
                tag="return_to_start",
            )
            phases["return"] = back
        if not self.native_terminal:
            # Outside the budget on purpose (see the docstring).
            phases["settle"] = int((await self.wait(steps=8))["executed_steps"])

        self.counters["primitives"] += 1
        self.observe()
        current = self.eef_state()
        measured = self.measured_openings()
        distances = {
            arm: distance_to_start(current[arm], self.ledger.start_poses[arm]) for arm in ARMS
        }
        within = {
            arm: bool(
                distances[arm]["max_axis_m"] <= RETURN_TOLERANCE_M
                and distances[arm]["rotation_deg"] <= RETURN_TOLERANCE_DEG
                and measured[arm] >= GRIPPER_OPEN_THRESHOLD
            )
            for arm in ARMS
        }
        status = self.status()
        result_dict = {
            "success": all(within[arm] for arm in selected),
            "within_native_tolerance": within,
            "distance_to_start": distances,
            "phases": phases,
            "stop_reason": "completed",
            "native_success": bool(status.get("native_success", False)),
            "remaining_steps": int(status.get("remaining_steps", 0)),
        }
        result_dict["ledger"] = self.ledger_payload(
            primitive="arx_x5_return_to_start",
            outcome="ok" if result_dict["success"] else "stopped",
            stop_reason="completed",
            executed_steps=0,
        )
        self._record(
            "arx_x5_return_to_start", {k: v for k, v in result_dict.items() if k != "phases"}
        )
        return result_dict

    async def vla_act(
        self, *, observation_id: str, subgoal: str, execute_steps: int
    ) -> dict[str, Any]:
        """Infer the frozen policy once and execute the first ``execute_steps`` rows."""
        if self.policy is None:
            raise RuntimeError("no VLA policy is connected in this run")
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(subgoal, str) or not subgoal.strip() or len(subgoal) > 512:
            raise ValueError("subgoal must be a non-empty string of at most 512 characters")
        execute_steps = _bounded_int(execute_steps, "execute_steps", 1, VLA_HORIZON)
        observation = self.observe()
        started = time.monotonic()
        raw, info = await asyncio.to_thread(self.policy.infer, observation, subgoal)
        inference_s = time.monotonic() - started
        if isinstance(info, (int, float)) and not isinstance(info, bool):
            inference_s = float(info)
        elif isinstance(info, Mapping) and isinstance(info.get("inference_s"), (int, float)):
            inference_s = float(info["inference_s"])
        actions = np.asarray(raw, np.float32)
        if actions.shape != (VLA_HORIZON, 14) or not np.isfinite(actions).all():
            raise ValueError("policy must return a finite (50, 14) action chunk")
        governed = actions.copy()
        governed[:, [6, 13]] = np.clip(governed[:, [6, 13]], 0.0, 1.0)
        rows = governed[:execute_steps]
        collected: list[Any] = []
        result = await self._one_chunk(rows, tag="vla_act", collect=self._collector(collected))
        executed = int(result.executed_steps)
        # A rejected chunk executed nothing, so the ledger stays unknown. Saying so is
        # the difference between a brain that re-establishes it and one that watches
        # every later primitive get refused for no stated reason.
        self.ledger.note(collected)
        self.counters["vla_calls"] += 1
        self.counters["vla_steps"] += executed
        self.counters["primitives"] += 1
        self.observe()
        result_dict = {
            "success": result.status in ("completed", "terminal"),
            "status": result.status,
            "reason": result.reason,
            "executed_steps": executed,
            "execute_steps": int(execute_steps),
            "inference_s": float(inference_s),
            "gripper_opening_range": {
                arm: [
                    float(rows[:, i * 7 + 6].min()),
                    float(rows[:, i * 7 + 6].max()),
                ]
                for i, arm in enumerate(ARMS)
            },
            "archive_proposal_id": None,
            "remaining_steps": int(self.status().get("remaining_steps", 0)),
        }
        result_dict["ledger"] = self.ledger_payload(
            primitive="arx_x5_vla_act",
            outcome="ok" if result_dict["success"] else "stopped",
            stop_reason=result.status,
            executed_steps=executed,
        )
        self._record("arx_x5_vla_act", result_dict)
        return result_dict

    async def reset(self, *, reason: str) -> dict[str, Any]:
        """Exploration only: abandon this attempt and relaunch a fresh simulator.

        Mode gating lives in ``rule-mode`` and in the profile whitelist, not here
        (contract §5) — the body's own precondition is only that a relaunch exists.
        """
        if self.relaunch is None:
            raise RuntimeError("reset unavailable: no relaunch configuration")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 512:
            raise ValueError("reason must be a non-empty string of at most 512 characters")
        await self.executor.cancel()
        try:
            # An abandoned attempt keeps a complete recording and no native score.
            self.backend.finish("model_stop")
        except Exception:  # noqa: BLE001 - a dead session must not block the relaunch
            pass
        close = getattr(self.backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass
        self.backend, self.executor, episode_id = await self.relaunch()
        self.ledger.clear()
        self.ledger.attempt += 1
        self.ledger.episode_id = str(episode_id)
        self.chunk_seq = 0
        self.native_terminal = False
        self.observe()
        # Clear-then-SEED, not clear alone (contract §2.2, design §3.2). `arx_x5_reset`
        # is one of the two capabilities that ESTABLISH the ledger; leaving both
        # channels `None` here refuses every analytic primitive afterwards — including
        # `arx_x5_wait` and `arx_x5_return_to_start`, the two escape hatches that exist
        # so the arms can still get home, and `finish(status="success")`, so the attempt
        # would get no native score at all. The value is the native command echoed in
        # the fresh observation (`states[i*7+6]` = `control_manager.prev_control` right
        # after a reset), which is a command and not a measurement, so §2.1 stands.
        notice = (
            "exploration only: this attempt carries no benchmark-valid native score; "
            "the archive records mode=exploration_only"
        )
        try:
            self.ledger.establish(
                {arm: commanded_state(self.obs or {}, arm) for arm in ARMS}
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            # A relaunch that already happened must not be undone by a bad observation.
            # Stay fail-closed (the channels are still `None` from `clear()`) and say so
            # in the result, rather than raising and leaving the caller with a swapped
            # backend it never heard about.
            notice += (
                "; WARNING: the reset observation carried no usable gripper command "
                f"({type(error).__name__}: {error}), so the actuator ledger is still "
                "unknown — run arx_x5_vla_act before any analytic hold"
            )
        self.capture_start_poses()
        self.counters["primitives"] += 1
        status = self.status()
        result_dict = {
            "success": True,
            "episode_id": str(episode_id),
            "attempt": int(self.ledger.attempt),
            "instruction": self.obs.get("instruction") if self.obs else None,
            "max_episode_steps": int(status.get("max_episode_steps", 0)),
            "start_poses": self.ledger.start_poses,
            "notice": notice,
        }
        result_dict["ledger"] = self.ledger_payload(
            primitive="arx_x5_reset", outcome="ok", stop_reason="reset", executed_steps=0
        )
        self._record("arx_x5_reset", {k: v for k, v in result_dict.items() if k != "start_poses"})
        return result_dict

    # -- finish ----------------------------------------------------------------------------

    async def _finish_hold(self, targets: Mapping[str, Mapping[str, Any]]) -> int:
        """Hold the pose until the native episode terminates.

        One RPC per row (contract §7.2): ``hold_block`` amortises ``observe`` and chunk
        bookkeeping, nothing else. The wall cost is simulator step time (~0.45 s/step in
        RPent), so a ~1000-step hold is ~7.5 minutes — which is where ``finish_wait_s``
        default 900 and ``per_step_budget_s`` default 20 come from, not a round-trip
        count. ``ledger.note`` is deliberately NOT called: the ledger must not drift
        while nothing is being commanded that the brain asked for.
        """
        self._held_steps = 0
        while not self.native_terminal and self._held_steps < 5000:
            try:
                proposal = self.backend.eef_joint_target(targets)
            except WorkingRangeError:
                break
            rows = [proposal["action"]] * self.hold_block
            result = await self._one_chunk(rows, tag="finish_hold", collect=None)
            self._held_steps += int(result.executed_steps)
            if result.status not in ("completed", "terminal"):
                break
            if result.status == "terminal":
                break
        self.counters["analytic_steps"] += self._held_steps
        return self._held_steps

    async def finish(
        self, *, status: str, summary: str, hold: bool | None = None
    ) -> dict[str, Any]:
        """Finalise the run. The native RoboDojo verdict is authoritative.

        ``hold`` is derived, not exposed on the capability:
        ``(status == "success") or not exploration``. An exploration close-out declared
        as a failure ends the episode immediately as ``model_stop`` — the recording
        stays complete and carries no native score, which is what an abandoned attempt
        is worth.

        The hold runs as a task and is waited on for at most ``finish_wait_s``. That
        bound is about **reporting**, not about stopping: on the bound the hold is left
        running and this call returns ``native_outcome: "pending"``, so the native
        evaluator can still reach its verdict while the brain gets an answer well inside
        its own tool timeout. :meth:`join_finish_hold` (or :meth:`close`) joins the
        detached hold afterwards and rewrites the verdict. Aborting instead would
        finalise the episode without native termination and forfeit the score, which is
        the one outcome this whole route exists to avoid.

        The four ``native_outcome`` values (contract §1.2):

        ``resolved``
            the hold reached native termination and the evaluator's verdict was read;
        ``pending``
            the verdict is not in yet — either the bound was hit and the hold is still
            running, or the hold finished and ``evaluation_outcome.json`` had not been
            written within the 5 s poll;
        ``timeout``
            the hold ended **without** native termination because it was cancelled from
            outside (the kernel reaped the execution); no score will arrive;
        ``error``
            ``backend.finish`` itself raised.
        """
        if status not in ("success", "failure"):
            raise ValueError("status must be 'success' or 'failure'")
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 4096:
            raise ValueError("summary must be a non-empty string of at most 4096 characters")
        requested_success = status == "success"
        if hold is None:
            hold = requested_success or not self.exploration
        # Counted once per `finish` CALL, before the branch, so the `counters` snapshot
        # is the same on the pending path (where the body returns early) as on the
        # resolved one. `join_finish_hold` does not count again: joining is not a second
        # primitive.
        self.counters["primitives"] += 1
        held = 0
        native_outcome = "resolved"

        if hold and not self.native_terminal:
            if await self._rearm():
                self.observe()
                self.ledger.require(*ARMS)
                targets = {a: self._hold_target(a) for a in ARMS}
                task = asyncio.create_task(self._finish_hold(targets))
                self._finish_hold_task = task
                done, _ = await asyncio.wait({task}, timeout=self.finish_wait_s)
                if not done:
                    # The bound is a REPORTING bound, not a kill switch. Cancelling the
                    # hold here — which is what this branch used to do — ends the episode
                    # without native termination, and the native score can then never
                    # arrive: `backend.finish("model_stop")` finalises a run the
                    # evaluator never got to judge. The whole route exists to get that
                    # score, so the hold keeps running detached and this call reports
                    # `pending`, which is the reference implementation's semantics
                    # (HarnessVLA `toolkit.py`: a daemon thread joined with a timeout,
                    # `native_outcome: "pending"` on the bound, the verdict landing in
                    # result.json when the run closes).
                    #
                    # The detached hold outlives its OEH lease on purpose: the execution
                    # that asked for this finish completes the moment this returns, so
                    # there is no lease left to heartbeat. Dropping the cancellation
                    # token here — rather than relying on the plugin's `finally` to
                    # restore it a few statements later — keeps the hold from being
                    # stopped by the reaping of the very execution it has outlived.
                    self.cancelled = None
                    self.heartbeat = None
                    self._finish_pending = {
                        "status": status,
                        "summary": summary,
                        "requested_success": requested_success,
                    }
                    held = self._held_steps
                    result_dict = self._pending_finish_result(
                        status=status,
                        summary=summary,
                        requested_success=requested_success,
                        held=held,
                    )
                    self._record("arx_x5_finish", result_dict)
                    return result_dict
                self._finish_hold_task = None
                try:
                    held = int(task.result())
                except asyncio.CancelledError:
                    # Cancelled from outside (the kernel reaped the execution), not by
                    # the bound: the hold is over and never reached native termination.
                    # `executor.execute` re-raises CancelledError after its stop dance,
                    # so it has to be swallowed here or it leaves this body through the
                    # capability and the brain never sees a result at all.
                    held = self._held_steps
                    native_outcome = "timeout"

        return await self._finalise_finish(
            status=status,
            summary=summary,
            requested_success=requested_success,
            held=held,
            native_outcome=native_outcome,
        )

    def _pending_finish_result(
        self, *, status: str, summary: str, requested_success: bool, held: int
    ) -> dict[str, Any]:
        """The contract §1.2 finish dict for a hold that outlived ``finish_wait_s``.

        ``status`` echoes what the brain asked for and ``native_outcome`` is
        ``"pending"``; ``success`` / ``native_success`` stay **false**, because nothing
        has been verified yet. Read the pair together: ``status`` is a claim,
        ``native_outcome`` says whether it has been judged. :meth:`join_finish_hold`
        rewrites both once the hold reaches native termination.
        """
        native_status = self.status()
        return {
            "_finish": True,
            "status": status,
            "summary": summary,
            "requested_success": requested_success,
            "success": False,
            "native_success": False,
            "native_score": None,
            "native_status": None,
            "native_control_steps": None,
            "held_steps_until_native_termination": int(held),
            "native_outcome": "pending",
            "counters": dict(self.counters),
            "note": (
                "the simulator is still holding the pose in the background; the native "
                "verdict and score are written when the hold reaches native termination "
                "and the run is closed (join_finish_hold / close)"
            ),
            "remaining_steps": int(native_status.get("remaining_steps", 0)),
        }

    async def _finalise_finish(
        self,
        *,
        status: str,
        summary: str,
        requested_success: bool,
        held: int,
        native_outcome: str,
    ) -> dict[str, Any]:
        """Close the episode out and read the native verdict. The one authority."""
        native: Mapping[str, Any] = {}
        try:
            # Still reachable after native termination: the simulator's stop latch
            # blocks `chunk_step` only.
            native = self.backend.finish("terminal" if self.native_terminal else "model_stop") or {}
        except Exception:  # noqa: BLE001
            native_outcome = "error"
        outcome: Mapping[str, Any] | None = None
        deadline = time.monotonic() + 5.0
        while True:
            try:
                outcome = self.backend.outcome()
            except Exception:  # noqa: BLE001
                outcome = None
            if outcome or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.05)
        if outcome is None and native_outcome == "resolved":
            # The hold DID reach native termination, but `evaluation_outcome.json` is
            # not on disk yet. Same word, same meaning as the bound-hit path: the native
            # verdict is not in.
            native_outcome = "pending"
        outcome = outcome or {}

        verified = bool(native.get("success")) or bool(outcome.get("native_success"))
        self.finish_result = {"native": dict(native), "outcome": dict(outcome)}
        result_dict = {
            "_finish": True,
            # A requested success never overrides the native verdict.
            "status": "success" if verified else ("failure" if requested_success else status),
            "summary": summary,
            "requested_success": requested_success,
            "success": verified,
            "native_success": verified,
            "native_score": outcome.get("native_score"),
            "native_status": outcome.get("status"),
            "native_control_steps": outcome.get("native_control_steps"),
            "held_steps_until_native_termination": int(held),
            "native_outcome": native_outcome,
            "counters": dict(self.counters),
        }
        self.finish_result_dict = result_dict
        self._record("arx_x5_finish", result_dict)
        return result_dict

    async def join_finish_hold(self, *, timeout_s: float | None = None) -> dict[str, Any] | None:
        """Await a detached finish hold and rewrite the native verdict.

        This is the join point the ``pending`` result promises. The runner calls it when
        the episode is being closed out (see :meth:`close`); until then the hold keeps
        re-commanding the frozen pose so the native evaluator can reach its own verdict.

        Returns the rewritten contract §1.2 finish dict, ``None`` if ``timeout_s``
        expired with the hold still running, and the last finish dict if there was no
        detached hold to join.
        """
        task = self._finish_hold_task
        if task is None:
            return self.finish_result_dict
        if timeout_s is None:
            await asyncio.gather(task, return_exceptions=True)
        else:
            _, pending = await asyncio.wait({task}, timeout=timeout_s)
            if pending:
                return None
        self._finish_hold_task = None
        request = self._finish_pending or {
            "status": "failure",
            "summary": "detached finish hold joined without a recorded request",
            "requested_success": False,
        }
        self._finish_pending = None
        return await self._finalise_finish(
            status=str(request["status"]),
            summary=str(request["summary"]),
            requested_success=bool(request["requested_success"]),
            held=self._held_steps,
            native_outcome="resolved",
        )

    async def close(self) -> dict[str, Any] | None:
        """Join any detached finish hold. Idempotent; safe when nothing is pending."""
        return await self.join_finish_hold()


__all__ = [
    "ARMS",
    "ArxBackend",
    "ArxEpisodeTerminal",
    "ArxLedger",
    "ArxLedgerUnknown",
    "ArxPolicy",
    "ArxPrimitives",
    "VLA_HORIZON",
    "WorkingRangeError",
]
