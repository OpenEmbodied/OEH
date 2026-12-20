"""Local, single-event-loop execution guard; separate from Rust OEH admission.

Backends must implement bounded, cooperative step/stop operations. This module
cannot prove a simulator or physical robot stopped: it requires an explicit backend
acknowledgement. One instance is the sole command owner of one backend; callers
must not expose that backend to other writers or create another owner for it.
"""

from __future__ import annotations

import asyncio
import time
import weakref
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol

from .contracts import ActionChunk, ActionSpace, ContractError, finite, identity_hash, integer, label

Action = tuple[int | float, ...]
StepObserver = Callable[[int, Action, Any], Awaitable[None]]
_OWNERS: dict[int, weakref.ReferenceType] = {}


@dataclass(frozen=True)
class StopAck:
    stopped: bool
    queue_cleared: bool
    detail: str = ""

    def __post_init__(self) -> None:
        if type(self.stopped) is not bool or type(self.queue_cleared) is not bool:
            raise ValueError("stop acknowledgement fields must be bool")
        if not isinstance(self.detail, str):
            raise ValueError("stop detail must be text")

    @property
    def acknowledged(self) -> bool:
        return self.stopped and self.queue_cleared

    def to_dict(self) -> dict[str, Any]:
        return {"stopped": self.stopped, "queue_cleared": self.queue_cleared, "detail": self.detail}


class Backend(Protocol):
    async def step(self, action: Action) -> Any:
        """Apply exactly this row and return its receipt after the step completes.

        Do not return merely because a command entered an asynchronous queue.
        A raised error means execution is uncertain; stopping is then required.
        A mapping receipt with ``terminal is True`` reports native episode end.
        """
        ...

    async def stop(self) -> StopAck:
        """Stop motion and clear queues, including previously submitted work."""
        ...


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    reason: str
    executed_steps: int
    epoch: int
    stop_ack: StopAck | None = None
    uncertain_step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "reason": self.reason, "executed_steps": self.executed_steps,
            "epoch": self.epoch, "stop_ack": self.stop_ack.to_dict() if self.stop_ack else None,
            "uncertain_step": self.uncertain_step,
        }


class _Interrupted(Exception):
    def __init__(self, reason: str):
        self.reason = reason


def _retrieve_error(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()


class GovernedExecutor:
    """Fail-closed packet checks, one active chunk, and acknowledged stopping.

    Call ``await reset(episode_id)``, then ``observe(sequence)`` before proposing.
    Every accepted chunk consumes its observation and chunk sequence. Replanning
    requires a newer observation. Cancel/reset immediately advance ``epoch`` and
    invalidate all late replies. Cancellation requires a reset before resuming.

    Deadlines use ``clock`` in THIS process. A robot range check is not collision,
    velocity, acceleration, or force validation. The optional OEH plugin provides
    a capability entry point; using this class directly does not exercise admission.
    """

    def __init__(self, backend: Backend, action_space: ActionSpace, model_id: str, *,
                 clock: Callable[[], float] = time.monotonic, stop_timeout_s: float = 1.0,
                 on_step: StepObserver | None = None):
        if not isinstance(action_space, ActionSpace):
            raise ValueError("action_space must be ActionSpace")
        identity_hash(model_id, "model_id")
        if finite(stop_timeout_s, "stop_timeout_s") <= 0:
            raise ValueError("stop_timeout_s must be positive")
        owner = _OWNERS.get(id(backend))
        if owner is not None and owner() is not None:
            raise ValueError("backend already has a GovernedExecutor owner")
        backend_key = id(backend)
        def release(ref: weakref.ReferenceType) -> None:
            if _OWNERS.get(backend_key) is ref:
                _OWNERS.pop(backend_key, None)
        _OWNERS[backend_key] = weakref.ref(self, release)
        self.backend = backend
        self.action_space = action_space
        self.model_id = model_id
        self.clock = clock
        self.stop_timeout_s = stop_timeout_s
        self.on_step = on_step
        self.epoch = 0
        self.episode_id: str | None = None
        self._observation_seq: int | None = None
        self._consumed_observation = -1
        self._last_chunk_seq = -1
        self._ready = False
        self._busy = False
        self._changed = asyncio.Event()
        self._pending_step: asyncio.Task | None = None
        self._pending_stops: set[asyncio.Task] = set()
        self._last_stop_task: asyncio.Task[StopAck] | None = None
        self._last_now: float | None = None

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def observation_seq(self) -> int | None:
        return self._observation_seq

    def _now(self) -> float:
        value = finite(self.clock(), "clock")
        if self._last_now is not None and value < self._last_now:
            raise ContractError("clock", "monotonic clock moved backwards")
        self._last_now = value
        return value

    def observe(self, sequence: int) -> None:
        """Publish a trusted local observation identifier after capture/validation."""
        integer(sequence, "observation sequence")
        if not self._ready or self._busy:
            raise ContractError("owner", "observation publication requires an idle, ready executor")
        if self._observation_seq is not None and sequence <= self._observation_seq:
            raise ContractError("observation", "observation sequence must strictly increase")
        self._observation_seq = sequence

    def _begin_stop(self) -> tuple[int, asyncio.Task[StopAck]]:
        self.epoch += 1
        self._ready = False
        self._changed.set()
        self._changed = asyncio.Event()
        previous = self._last_stop_task
        task = asyncio.create_task(self._quiesce(previous))
        task.add_done_callback(_retrieve_error)
        self._last_stop_task = task
        return self.epoch, task

    async def _bounded_wait(self, task: asyncio.Task) -> bool:
        done, _ = await asyncio.wait({task}, timeout=self.stop_timeout_s)
        return bool(done)

    async def _backend_stop(self) -> StopAck:
        task = asyncio.create_task(self.backend.stop())
        self._pending_stops.add(task)
        task.add_done_callback(self._pending_stops.discard)
        task.add_done_callback(_retrieve_error)
        if not await self._bounded_wait(task):
            # Do not cancel a stop call: cancellation is not an acknowledgement.
            return StopAck(False, False, "backend stop acknowledgement timed out")
        try:
            ack = task.result()
        except (Exception, asyncio.CancelledError) as error:
            return StopAck(False, False, f"backend stop failed: {type(error).__name__}")
        if not isinstance(ack, StopAck):
            return StopAck(False, False, "backend did not return StopAck")
        return ack

    async def _quiesce(self, previous: asyncio.Task[StopAck] | None) -> StopAck:
        if previous is not None and not previous.done():
            if not await self._bounded_wait(previous):
                return StopAck(False, False, "previous stop still pending")
        for pending in tuple(self._pending_stops):
            if not await self._bounded_wait(pending):
                return StopAck(False, False, "previous backend stop still pending")
        step = self._pending_step
        was_in_flight = step is not None and not step.done()
        ack = await self._backend_stop()
        if not ack.acknowledged:
            return ack
        if was_in_flight:
            if not step.done() and not await self._bounded_wait(step):
                return StopAck(False, False, "in-flight step has not settled after stop")
            # A late-completing step cannot leave new effects after the final ack.
            ack = await self._backend_stop()
        return ack

    async def cancel(self) -> StopAck:
        """Invalidate old packets and await a bounded backend stop acknowledgement."""
        _, task = self._begin_stop()
        return await asyncio.shield(task)

    async def reset(self, episode_id: str) -> int:
        """Stop/clear old work before arming a new epoch; never resets clock history.

        This does not reset simulator state. The trusted caller resets/captures the
        simulator separately before publishing the first observation.
        """
        label(episode_id, "episode_id")
        epoch, task = self._begin_stop()
        ack = await asyncio.shield(task)
        if not ack.acknowledged:
            raise ContractError("stop_unacknowledged", ack.detail)
        if epoch != self.epoch:
            raise ContractError("superseded", "reset was superseded by another stop/reset")
        self.episode_id = episode_id
        self._observation_seq = None
        self._consumed_observation = -1
        self._last_chunk_seq = -1
        self._ready = True
        return epoch

    def _validate(self, chunk: ActionChunk) -> None:
        if not isinstance(chunk, ActionChunk):
            raise ContractError("schema", "chunk must be ActionChunk")
        if self._busy:
            raise ContractError("owner", "another chunk owns the backend")
        if chunk.epoch != self.epoch:
            raise ContractError("epoch", "chunk belongs to an invalidated epoch")
        if not self._ready:
            raise ContractError("halted", "acknowledged reset required")
        if chunk.episode_id != self.episode_id:
            raise ContractError("episode", "episode mismatch")
        if chunk.action_space_id != self.action_space.action_space_id:
            raise ContractError("action_space", "action space identity mismatch")
        if chunk.model_id != self.model_id:
            raise ContractError("model", "model identity mismatch")
        if chunk.chunk_seq <= self._last_chunk_seq:
            raise ContractError("replay", "chunk sequence already consumed or out of order")
        if chunk.observation_seq != self._observation_seq or chunk.observation_seq <= self._consumed_observation:
            raise ContractError("observation", "chunk is not bound to a fresh current observation")
        if self._now() >= chunk.deadline_monotonic_s:
            raise ContractError("expired", "chunk deadline has expired")
        self.action_space.validate_actions(chunk.actions)

    def _interrupt_reason(self, chunk: ActionChunk, cancelled: asyncio.Event) -> str | None:
        if chunk.epoch != self.epoch:
            return "epoch"
        if cancelled.is_set():
            return "cancelled"
        if self._now() >= chunk.deadline_monotonic_s:
            return "expired"
        return None

    async def execute(self, chunk: ActionChunk, *, cancelled: asyncio.Event | None = None,
                      heartbeat: Callable[[], None] | None = None,
                      on_step: StepObserver | None = None) -> ExecutionResult:
        """Execute the permitted prefix unchanged, stopping on cancellation/failure.

        ``on_step`` records actual successful backend receipts, including a step
        that settles while a stop is being acknowledged. A callback failure stops
        further execution. A timed-out unsettled step is explicitly uncertain.
        """
        try:
            self._validate(chunk)
        except ContractError as error:
            return ExecutionResult("rejected", error.code, 0, getattr(chunk, "epoch", self.epoch))
        cancelled = cancelled if cancelled is not None else asyncio.Event()
        observer = on_step if on_step is not None else self.on_step
        self._busy = True
        self._last_chunk_seq = chunk.chunk_seq
        self._consumed_observation = chunk.observation_seq
        changed = self._changed
        executed = 0
        step: asyncio.Task | None = None
        step_index: int | None = None
        recorded = False
        reason = "completed"
        external_task_cancelled = False
        stop_ack: StopAck | None = None
        uncertain: int | None = None
        cancel_wait = asyncio.create_task(cancelled.wait())
        epoch_wait = asyncio.create_task(changed.wait())
        try:
            for index, row in enumerate(chunk.actions[:chunk.execute_prefix]):
                issue = self._interrupt_reason(chunk, cancelled)
                if issue:
                    raise _Interrupted(issue)
                if heartbeat:
                    heartbeat()
                step_index, recorded = index, False
                step = asyncio.create_task(self.backend.step(row))
                step.add_done_callback(_retrieve_error)
                self._pending_step = step
                done, _ = await asyncio.wait(
                    {step, cancel_wait, epoch_wait}, return_when=asyncio.FIRST_COMPLETED,
                    timeout=max(0.0, chunk.deadline_monotonic_s - self._now()),
                )
                if step not in done:
                    raise _Interrupted(self._interrupt_reason(chunk, cancelled) or "expired")
                receipt = step.result()
                executed += 1
                recorded = True
                if observer:
                    await observer(index, row, receipt)
                issue = self._interrupt_reason(chunk, cancelled)
                if issue:
                    raise _Interrupted(issue)
                if isinstance(receipt, Mapping) and receipt.get("terminal") is True:
                    raise _Interrupted("native_terminal")
            return ExecutionResult("completed", "completed", executed, chunk.epoch)
        except _Interrupted as error:
            reason = error.reason
        except ContractError as error:
            reason = error.code
        except asyncio.CancelledError:
            reason = "cancelled"
            external_task_cancelled = True
        except Exception as error:
            reason = f"backend_or_recorder:{type(error).__name__}"
        finally:
            cancel_wait.cancel()
            epoch_wait.cancel()
            # Completion has no stop requirement: backend.step is a completed-step
            # receipt, not a queued command. Interruptions always require an ack.
            if reason != "completed":
                if chunk.epoch == self.epoch:
                    _, stop_task = self._begin_stop()
                else:
                    stop_task = self._last_stop_task
                if stop_task is not None:
                    stop_ack = await asyncio.shield(stop_task)
                if step is not None and not recorded:
                    if not step.done():
                        uncertain = step_index
                    elif step.cancelled():
                        uncertain = step_index
                    else:
                        try:
                            receipt = step.result()
                        except Exception:
                            uncertain = step_index
                        else:
                            executed += 1
                            if observer:
                                try:
                                    await observer(step_index, chunk.actions[step_index], receipt)
                                except Exception:
                                    reason = "recorder_failed_after_stop"
                if stop_ack is None or not stop_ack.acknowledged:
                    reason = f"stop_unacknowledged:{reason}"
            if self._pending_step is not None and self._pending_step.done():
                self._pending_step = None
            self._busy = False
        if external_task_cancelled:
            raise asyncio.CancelledError
        status = ("terminal" if reason == "native_terminal" else
                  "cancelled" if reason in ("cancelled", "epoch") else "stopped")
        return ExecutionResult(status, reason, executed, chunk.epoch, stop_ack, uncertain)
