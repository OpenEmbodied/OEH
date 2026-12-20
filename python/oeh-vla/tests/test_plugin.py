import asyncio
import unittest

from oeh_sdk import ExecCtx
from oeh_vla.contracts import ActionChunk, ActionSpace
from oeh_vla.executor import GovernedExecutor, StopAck
from oeh_vla.plugin import CAPABILITY_NAME, VLAExecutionError, VLAPlugin

MODEL = "sha256:" + "a" * 64
ROW = (0.0,) * 6 + (0.5,) + (0.0,) * 6 + (0.5,)


class FixtureClient:
    """SDK transport fixture, not a running Rust kernel/admission pipeline."""
    def __init__(self):
        self.closed = asyncio.Event()
        self.notifications = []
        self.calls = []
        self.handlers = {}

    def on_notification(self, method, fn):
        self.handlers[method] = fn

    def on_request(self, method, fn):
        self.handlers[method] = fn

    async def call(self, method, params, timeout=None):
        self.calls.append((method, params))
        if method == "plugin/register":
            return {"fiber_id": 1, "state": "active", "heartbeat_ms": 1000, "streams": []}
        return {}

    def notify(self, method, params):
        self.notifications.append((method, params))


class Backend:
    def __init__(self):
        self.rows = []
        self.stops = 0
        self.stopped = asyncio.Event()
        self.step_started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.terminal = False

    async def step(self, row):
        self.step_started.set()
        await self.release.wait()
        self.rows.append(row)
        return {"terminal": self.terminal}

    async def stop(self):
        self.stops += 1
        self.stopped.set()
        self.release.set()
        return StopAck(True, True)


class PluginTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend = Backend()
        space = ActionSpace((-2.0,) * 6 + (0.0,) + (-2.0,) * 6 + (0.0,),
                            (2.0,) * 6 + (1.0,) + (2.0,) * 6 + (1.0,), "synthetic-test-fixture")
        self.executor = GovernedExecutor(self.backend, space, MODEL, clock=lambda: 100.0)
        await self.executor.reset("ep")
        self.executor.observe(0)
        self.client = FixtureClient()
        self.plugin = VLAPlugin(self.executor, heartbeat_interval_s=0.01)
        self.packet = ActionChunk("ep", self.executor.epoch, 0, 0, space.action_space_id,
                                  MODEL, 110.0, (ROW,) * 3, 3)
        self.ctx = ExecCtx(self.client, "exec", "trace", self.packet.to_dict())

    async def asyncTearDown(self):
        await self.plugin.unregister()

    async def test_declares_motion_capability_with_strict_wire_schema(self):
        declaration = self.plugin._caps[CAPABILITY_NAME]
        self.assertEqual(declaration.class_, "motion")
        self.assertEqual(declaration.risk_level, "high")
        self.assertFalse(declaration.params_schema["additionalProperties"])
        await self.plugin.register(self.client)
        declared = self.client.calls[0][1]["capabilities"][0]
        self.assertEqual(declared["name"], CAPABILITY_NAME)

    async def test_body_preserves_actions_and_reports_completed(self):
        result = await self.plugin.execute_chunk(self.packet.to_dict(), self.ctx)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.backend.rows, [ROW] * 3)
        self.assertTrue(any(m == "capability/heartbeat" for m, _ in self.client.notifications))

    async def test_rejection_is_not_reported_as_successful_capability(self):
        await self.plugin.execute_chunk(self.packet.to_dict(), self.ctx)
        with self.assertRaises(VLAExecutionError) as captured:
            await self.plugin.execute_chunk(self.packet.to_dict(), self.ctx)
        self.assertEqual(captured.exception.result.reason, "replay")

    async def test_cooperative_sdk_cancellation_has_backend_ack(self):
        self.ctx.cancelled.set()
        with self.assertRaises(VLAExecutionError) as captured:
            await self.plugin.execute_chunk(self.packet.to_dict(), self.ctx)
        self.assertTrue(captured.exception.result.stop_ack.acknowledged)
        self.assertEqual(self.backend.rows, [])
        self.assertTrue(self.plugin.last_stop_ack.acknowledged)

    async def test_native_terminal_is_a_successful_capability_outcome(self):
        self.backend.terminal = True
        result = await self.plugin.execute_chunk(self.packet.to_dict(), self.ctx)
        self.assertEqual(result["status"], "terminal")
        self.assertEqual(result["executed_steps"], 1)
        self.assertTrue(result["stop_ack"]["queue_cleared"])

    async def test_connection_loss_stops_inflight_prefix(self):
        await self.plugin.register(self.client)
        self.backend.release.clear()
        task = asyncio.create_task(self.plugin.execute_chunk(self.packet.to_dict(), self.ctx))
        await asyncio.wait_for(self.backend.step_started.wait(), 1)
        self.client.closed.set()
        with self.assertRaises(VLAExecutionError):
            await asyncio.wait_for(task, 1)
        await asyncio.wait_for(self.plugin._watcher, 1)
        self.assertTrue(self.plugin.last_stop_ack.acknowledged)
        self.assertFalse(self.executor.ready)
        self.assertEqual(len(self.backend.rows), 1)

    async def test_disposal_stops_even_when_no_chunk_is_running(self):
        await self.plugin.register(self.client)
        self.plugin.disposed.set()
        await asyncio.wait_for(self.plugin._watcher, 1)
        self.assertTrue(self.plugin.last_stop_ack.acknowledged)
        self.assertFalse(self.executor.ready)

    async def test_long_step_receives_periodic_lease_heartbeat(self):
        self.backend.release.clear()
        task = asyncio.create_task(self.plugin.execute_chunk(self.packet.to_dict(), self.ctx))
        await self.backend.step_started.wait()
        await asyncio.sleep(0.035)
        self.backend.release.set()
        await task
        beats = [m for m, _ in self.client.notifications if m == "capability/heartbeat"]
        self.assertGreaterEqual(len(beats), 2)


if __name__ == "__main__":
    unittest.main()
