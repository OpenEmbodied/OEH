"""Optional OEH SDK motion capability for the local VLA executor.

Register this plugin and propose its capability through the running kernel to
exercise OEH admission. Calling the body or executor directly is only a local
contract test. This module contains no simulator/robot implementation.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from oeh_sdk import Client, ExecCtx, Plugin

from .contracts import ActionChunk, action_chunk_json_schema
from .executor import ExecutionResult, GovernedExecutor, StopAck

CAPABILITY_NAME = "arx_x5.execute_chunk"


class VLAExecutionError(RuntimeError):
    """Cause SDK capability/result to report ok=false with the stop evidence."""

    def __init__(self, result: ExecutionResult):
        self.result = result
        super().__init__(json.dumps(result.to_dict(), sort_keys=True, allow_nan=False))


class VLAPlugin(Plugin):
    """One executor, one motion capability, stop on disposal or transport loss.

    Episode reset and trusted observation publication are local supervisor calls,
    not model-callable capabilities. ``last_stop_ack`` is explicit evidence from
    the backend, and may be negative; a cancellation signal alone is no evidence.
    """

    def __init__(self, executor: GovernedExecutor, *, name: str = "oeh-vla-arx-x5",
                 heartbeat_interval_s: float = 0.25):
        if not 0 < heartbeat_interval_s < float("inf"):
            raise ValueError("heartbeat interval must be finite and positive")
        super().__init__(name=name, provide=["adapter.arx_x5.vla"])
        self.executor = executor
        self.heartbeat_interval_s = heartbeat_interval_s
        self.last_stop_ack: StopAck | None = None
        self._watcher: asyncio.Task | None = None
        self.capability(CAPABILITY_NAME, "motion", "high", action_chunk_json_schema())(self.execute_chunk)

    async def _hold_lease(self, ctx: ExecCtx) -> None:
        while True:
            ctx.heartbeat()
            await asyncio.sleep(self.heartbeat_interval_s)

    async def execute_chunk(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        chunk = ActionChunk.from_dict(params)
        if self.disposed.is_set() or (self._client is not None and self._client.closed.is_set()):
            await self.executor.cancel()
            raise RuntimeError("plugin unavailable; backend stopped or latched closed")
        lease = asyncio.create_task(self._hold_lease(ctx))
        try:
            result = await self.executor.execute(chunk, cancelled=ctx.cancelled)
        finally:
            lease.cancel()
            await asyncio.gather(lease, return_exceptions=True)
        if result.stop_ack is not None:
            self.last_stop_ack = result.stop_ack
        if result.status not in ("completed", "terminal"):
            raise VLAExecutionError(result)
        return result.to_dict()

    async def register(self, client: Client, timeout: float | None = None):
        if self._watcher is not None and not self._watcher.done():
            raise RuntimeError("VLA plugin is already watching a registered connection")
        result = await super().register(client, timeout)
        self._watcher = asyncio.create_task(self._watch_connection(client))
        return result

    async def _watch_connection(self, client: Client) -> None:
        disposed = asyncio.create_task(self.disposed.wait())
        closed = asyncio.create_task(client.closed.wait())
        try:
            await asyncio.wait({disposed, closed}, return_when=asyncio.FIRST_COMPLETED)
            self.last_stop_ack = await self.executor.cancel()
        finally:
            disposed.cancel()
            closed.cancel()
            await asyncio.gather(disposed, closed, return_exceptions=True)

    async def unregister(self) -> None:
        # Stop before SDK unregister cancels capability tasks. The executor also
        # handles task cancellation, but this preserves an observable final ack.
        self.last_stop_ack = await self.executor.cancel()
        await super().unregister()
        watcher = self._watcher
        self._watcher = None
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
