"""Offline doubles for the ARX X5 primitives: no simulator, no policy server, no kernel.

The IK target is encoded as a **real 14-vector of joint angles** — for arm ``i``,
``joints[i*7:i*7+3]`` is the ``link6`` position in metres, ``joints[i*7+3:i*7+6]`` is its
rotation vector, and ``joints[i*7+6]`` is the commanded opening. That matters: a fake
that returned a ticket id in slot 0 (as the RPent test double did) is destroyed by
``speed < 1`` interpolation, so one fake could not cover both the carry-mode and the
full-speed paths. This one covers both.

Switches, all off by default:

``proposal_delta``
    Uniform mode: ``eef_joint_target`` proposes ``joints + delta`` on all fourteen
    channels (slots 6/13 clipped into ``[0, 1]``). This is the carry-mode probe: with
    ``speed 0.25`` the arm joints must advance by ``delta * 0.25`` while the gripper
    channels carry the full ``delta``.
``unsolvable_after``
    Raise :class:`WorkingRangeError` once this many IK calls have succeeded.
``terminal_at_step``
    Report ``terminal`` from this native step onwards.
``stop_ack``
    ``False`` makes every stop acknowledgement negative, which latches the executor.
``held_width``
    Per arm: the measured opening to report while the command is a squeeze. This is the
    object's width, and it is what separates ``measured_gripper_openings`` from
    ``states[6]`` — the whole point of design §1.1.
``succeed_when_home_after``
    Native success flips true from this native step onwards.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any

import numpy as np

from oeh_vla.arx_ledger import ARMS, q_angle, q_unit, rotvec_to_q
from oeh_vla.arx_primitives import ArxPrimitives, WorkingRangeError
from oeh_vla.contracts import ActionSpace
from oeh_vla.executor import GovernedExecutor, StopAck

MODEL_ID = "sha256:" + "b" * 64

#: Joints are generous; the two gripper channels are the normalised ``[0, 1]`` the
#: contract requires.
ACTION_SPACE = ActionSpace(
    (-5.0,) * 6 + (0.0,) + (-5.0,) * 6 + (0.0,),
    (5.0,) * 6 + (1.0,) + (5.0,) * 6 + (1.0,),
    "arx-x5-offline-fixture",
)

#: Neutral start posture: two arms 30 cm out, identity attitude, grippers open.
START_JOINTS = np.array(
    [0.30, 0.20, 0.25, 0.0, 0.0, 0.0, 1.0, 0.30, -0.20, 0.25, 0.0, 0.0, 0.0, 1.0],
    dtype=np.float32,
)


class FakeClock:
    """A clock that only moves when a test moves it. Handed to executor AND primitives."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)


class CountingExecutor(GovernedExecutor):
    """A real :class:`GovernedExecutor` that counts the calls the contract pins."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.observe_calls = 0
        self.reset_calls = 0
        self.cancel_calls = 0
        self.chunks: list[Any] = []

    def observe(self, sequence: int) -> None:
        self.observe_calls += 1
        return super().observe(sequence)

    async def reset(self, episode_id: str) -> int:
        self.reset_calls += 1
        return await super().reset(episode_id)

    async def cancel(self) -> StopAck:
        self.cancel_calls += 1
        return await super().cancel()

    async def execute(self, chunk: Any, **kwargs: Any) -> Any:
        self.chunks.append(chunk)
        return await super().execute(chunk, **kwargs)


class FakeArxBackend:
    """Contract §6, offline. One episode, one owner, synchronous physics."""

    def __init__(
        self,
        *,
        episode_id: str = "ep-fake-1",
        max_episode_steps: int = 1_000,
        joints: Any = None,
        proposal_delta: float | None = None,
        uniform_error: float = 1.0,
        uniform_decay: float = 0.01,
        unsolvable_after: int | None = None,
        terminal_at_step: int | None = None,
        stop_ack: bool = True,
        held_width: dict[str, float] | None = None,
        succeed_when_home_after: int | None = None,
        instruction: str = "organize the table",
    ) -> None:
        self.episode_id = episode_id
        self.step_id = 0
        self.max_episode_steps = int(max_episode_steps)
        self.joints = np.array(START_JOINTS if joints is None else joints, dtype=np.float32)
        self.proposal_delta = proposal_delta
        self.uniform_error = float(uniform_error)
        self.uniform_decay = float(uniform_decay)
        self.unsolvable_after = unsolvable_after
        self.terminal_at_step = terminal_at_step
        self.stop_ack = bool(stop_ack)
        self.held_width = dict(held_width or {})
        self.succeed_when_home_after = succeed_when_home_after
        self.instruction = instruction

        self.ik_calls = 0
        self.steps = 0
        self.stops = 0
        self.resumes = 0
        self.executed_rows: list[tuple[float, ...]] = []
        self.proposals: list[list[float]] = []
        self.finish_calls: list[str] = []
        self.outcome_data: dict[str, Any] | None = {
            "native_success": False,
            "native_score": 0.0,
            "status": "timeout",
            "native_control_steps": 0,
        }
        self.terminated = False
        self.truncated = False
        self.native_success = False
        self.finished = False
        #: Cleared by a test that wants a step to block (lease heartbeat probes).
        self.release = asyncio.Event()
        self.release.set()
        self.step_started = asyncio.Event()

    # -- geometry -------------------------------------------------------------------------

    def pose(self, arm: str) -> dict[str, Any]:
        i = ARMS.index(arm)
        block = self.joints[i * 7 : i * 7 + 7]
        return {
            "position": [float(x) for x in block[0:3]],
            "quaternion_wxyz": q_unit(rotvec_to_q([float(x) for x in block[3:6]])),
            "commanded": float(block[6]),
        }

    def measured_opening(self, arm: str) -> float:
        commanded = self.pose(arm)["commanded"]
        width = self.held_width.get(arm)
        if width is not None and commanded < 0.5:
            return float(width)
        return float(commanded)

    # -- contract §6 ------------------------------------------------------------------------

    def eef_joint_target(self, targets: Any) -> dict[str, Any]:
        self.ik_calls += 1
        for arm in ARMS:
            target = targets[arm]
            if len(target["position"]) != 3 or type(target["gripper_closed"]) is not bool:
                raise ValueError("malformed IK target")
        if self.unsolvable_after is not None and self.ik_calls > self.unsolvable_after:
            raise WorkingRangeError(
                "the arm is outside the solver's working range at this posture"
            )
        action = np.array(self.joints, dtype=np.float32)
        diagnostics: dict[str, Any] = {}
        if self.proposal_delta is not None:
            action = action + float(self.proposal_delta)
            action[[6, 13]] = np.clip(action[[6, 13]], 0.0, 1.0)
            for arm in ARMS:
                diagnostics[arm] = self._diagnostics(self.uniform_error, 0.0)
            self.uniform_error = max(0.0, self.uniform_error - self.uniform_decay)
        else:
            for i, arm in enumerate(ARMS):
                current = self.pose(arm)
                target = targets[arm]
                goal = np.asarray(target["position"], dtype=float)
                here = np.asarray(current["position"], dtype=float)
                delta = goal - here
                distance = float(np.linalg.norm(delta))
                if distance > 0.02:
                    delta = delta * (0.02 / distance)
                rotation = float(q_angle(target["quaternion_wxyz"], current["quaternion_wxyz"]))
                action[i * 7 : i * 7 + 3] = np.asarray(here + delta, dtype=np.float32)
                here_r = np.asarray(self._rotvec(current["quaternion_wxyz"]), dtype=float)
                goal_r = np.asarray(self._rotvec(target["quaternion_wxyz"]), dtype=float)
                step_r = goal_r - here_r
                travel = float(np.linalg.norm(step_r))
                if travel > 0.1:
                    step_r = step_r * (0.1 / travel)
                action[i * 7 + 3 : i * 7 + 6] = np.asarray(here_r + step_r, dtype=np.float32)
                action[i * 7 + 6] = float(np.clip(float(target["gripper_opening"]), 0.0, 1.0))
                diagnostics[arm] = self._diagnostics(distance, rotation)
        self.proposals.append([float(x) for x in action])
        return {"action": [float(x) for x in action], "diagnostics": diagnostics}

    @staticmethod
    def _rotvec(q: Any) -> list[float]:
        v = np.asarray(q_unit(q), dtype=float)
        w = float(np.clip(v[0], -1.0, 1.0))
        angle = 2.0 * math.acos(w)
        sine = math.sqrt(max(0.0, 1.0 - w * w))
        if sine < 1e-9:
            return [0.0, 0.0, 0.0]
        if angle > math.pi:
            angle -= 2.0 * math.pi
        return [float(x / sine * angle) for x in v[1:]]

    @staticmethod
    def _diagnostics(position_error: float, rotation_error: float) -> dict[str, Any]:
        return {
            "target_position_error_m": float(position_error),
            "target_rotation_error_rad": float(rotation_error),
            "proposed_joint_delta": [0.0] * 6,
            "bounded_task_delta": [0.0] * 6,
            "joint_limit_margin_rad": 0.9,
            "joints_near_limit": [],
            "joints_frozen_at_limit": [],
            "method": "offline-fixture",
        }

    async def step(self, action: Any) -> dict[str, Any]:
        self.step_started.set()
        await self.release.wait()
        row = tuple(float(v) for v in action)
        if len(row) != 14:
            raise ValueError("action must be a 14-vector")
        self.executed_rows.append(row)
        self.joints = np.asarray(row, dtype=np.float32)
        self.steps += 1
        self.step_id += 1
        if self.terminal_at_step is not None and self.step_id >= self.terminal_at_step:
            self.terminated = True
        if self.step_id >= self.max_episode_steps:
            self.truncated = True
        if self.succeed_when_home_after is not None and self.step_id >= self.succeed_when_home_after:
            self.native_success = True
        terminal = bool(self.terminated or self.truncated)
        return {
            "executed_action": list(row),
            "obs": self.observe(),
            "step_id": int(self.step_id),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "success": bool(self.native_success),
            "terminal": terminal,
        }

    async def stop(self) -> StopAck:
        self.stops += 1
        self.release.set()
        return StopAck(self.stop_ack, self.stop_ack, "" if self.stop_ack else "fixture refused")

    async def resume(self) -> None:
        self.resumes += 1

    def observe(self, *, rgbd: bool = False) -> dict[str, Any]:
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        observation: dict[str, Any] = {
            "cam_high": image,
            "cam_left_wrist": image,
            "cam_right_wrist": image,
            "states": [float(x) for x in self.joints],
            "eef_positions": [self.pose(arm)["position"] for arm in ARMS],
            "eef_quaternions_wxyz": [self.pose(arm)["quaternion_wxyz"] for arm in ARMS],
            "measured_gripper_openings": {arm: self.measured_opening(arm) for arm in ARMS},
            "instruction": self.instruction,
            "remaining_steps": max(0, self.max_episode_steps - self.step_id),
        }
        if rgbd:
            observation["rgbd"] = {}
            observation["camera_convention"] = "gl"
        return observation

    def status(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "step_id": int(self.step_id),
            "max_episode_steps": int(self.max_episode_steps),
            "remaining_steps": max(0, self.max_episode_steps - self.step_id),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "native_success": bool(self.native_success),
            "finished": bool(self.finished),
            "complete": bool(self.terminated or self.truncated),
        }

    def finish(self, reason: str) -> dict[str, Any]:
        self.finish_calls.append(reason)
        self.finished = True
        return {
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "success": bool(self.native_success),
            "reason": reason,
        }

    def outcome(self) -> dict[str, Any] | None:
        return self.outcome_data

    def close(self) -> None:
        self.finished = True


class FakePolicy:
    """A frozen-VLA double. Returns one deterministic ``(50, 14)`` chunk per call."""

    def __init__(self, base: Any = None, gripper: float = 0.0, inference_s: float = 0.25) -> None:
        self.base = np.array(START_JOINTS if base is None else base, dtype=np.float32)
        self.gripper = float(gripper)
        self.inference_s = float(inference_s)
        self.calls: list[tuple[dict[str, Any], str | None]] = []

    def infer(self, observation: Any, prompt: str | None = None) -> tuple[np.ndarray, float]:
        self.calls.append((dict(observation), prompt))
        rows = np.repeat(self.base.reshape(1, 14), 50, axis=0).astype(np.float32)
        rows[:, 6] = self.gripper
        rows[:, 13] = self.gripper
        return rows, self.inference_s


class FixtureClient:
    """SDK transport fixture, not a running kernel: no admission, no rule chain."""

    def __init__(self) -> None:
        self.closed = asyncio.Event()
        self.notifications: list[tuple[str, dict]] = []
        self.calls: list[tuple[str, dict]] = []
        self.handlers: dict[str, Any] = {}

    def on_notification(self, method: str, fn: Any) -> None:
        self.handlers[method] = fn

    def on_request(self, method: str, fn: Any) -> None:
        self.handlers[method] = fn

    async def call(self, method: str, params: dict, timeout: float | None = None) -> dict:
        self.calls.append((method, params))
        if method == "plugin/register":
            return {"fiber_id": 1, "state": "active", "heartbeat_ms": 1000, "streams": []}
        return {}

    def notify(self, method: str, params: dict) -> None:
        self.notifications.append((method, params))

    def events(self, kind: str | None = None) -> list[dict]:
        found = [p for m, p in self.calls if m == "event/emit"]
        return [p for p in found if kind is None or p.get("kind") == kind]


async def make_primitives(
    backend: FakeArxBackend | None = None,
    *,
    clock: FakeClock | None = None,
    exploration: bool = False,
    policy: Any = None,
    writer: Any = None,
    relaunch: Any = None,
    establish_ledger: bool = True,
    capture_start: bool = True,
    **backend_kwargs: Any,
) -> tuple[FakeArxBackend, CountingExecutor, ArxPrimitives, FakeClock]:
    """Wire a backend, a real executor and the primitives on ONE shared clock."""
    backend = backend if backend is not None else FakeArxBackend(**backend_kwargs)
    clock = clock if clock is not None else FakeClock()
    executor = CountingExecutor(backend, ACTION_SPACE, MODEL_ID, clock=clock)
    await executor.reset(backend.episode_id)
    primitives = ArxPrimitives(
        backend,
        executor,
        model_id=MODEL_ID,
        episode_id=backend.episode_id,
        exploration=exploration,
        policy=policy,
        writer=writer,
        relaunch=relaunch,
        clock=clock,
        per_step_budget_s=20.0,
    )
    primitives.observe()
    if capture_start:
        primitives.capture_start_poses()
    if establish_ledger:
        # What `arx_x5_vla_act` or `arx_x5_reset` would have established.
        primitives.ledger.gripper_cmd = {
            arm: float(backend.pose(arm)["commanded"]) for arm in ARMS
        }
    return backend, executor, primitives, clock
