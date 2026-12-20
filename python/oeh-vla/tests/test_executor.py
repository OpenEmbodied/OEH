import asyncio
import time
import unittest
from dataclasses import replace

from oeh_vla.contracts import ActionChunk, ActionSpace, ContractError
from oeh_vla.executor import GovernedExecutor, StopAck

MODEL = "sha256:" + "a" * 64
ROW = (0.123456789,) * 6 + (0.5,) + (-0.0,) * 6 + (1.0,)


def fixture_space():
    return ActionSpace((-2.0,) * 6 + (0.0,) + (-2.0,) * 6 + (0.0,),
                       (2.0,) * 6 + (1.0,) + (2.0,) * 6 + (1.0,), "synthetic-test-fixture")


class Backend:
    def __init__(self):
        self.rows = []
        self.stops = 0
        self.ack = StopAck(True, True, "fixture queue empty")
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block_step = False
        self.stop_releases = True
        self.error = None

    async def step(self, row):
        self.started.set()
        if self.block_step:
            await self.release.wait()
        if self.error:
            raise self.error
        self.rows.append(row)
        return {"step": len(self.rows)}

    async def stop(self):
        self.stops += 1
        if self.stop_releases:
            self.release.set()
        return self.ack


class ExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend = Backend()
        self.now = 100.0
        self.executor = GovernedExecutor(self.backend, fixture_space(), MODEL,
                                         clock=lambda: self.now, stop_timeout_s=0.05)
        await self.executor.reset("ep")
        self.executor.observe(0)

    def chunk(self, **changes):
        packet = ActionChunk("ep", self.executor.epoch, 0, 0, self.executor.action_space.action_space_id,
                             MODEL, self.now + 10.0, (ROW, ROW, ROW), 3)
        return replace(packet, **changes)

    async def block(self):
        self.backend.block_step = True
        self.backend.release.clear()
        task = asyncio.create_task(self.executor.execute(self.chunk()))
        await asyncio.wait_for(self.backend.started.wait(), 1)
        return task

    async def test_preserves_values_and_requested_prefix(self):
        records = []
        async def record(index, row, receipt):
            records.append((index, row, receipt))
        result = await self.executor.execute(self.chunk(execute_prefix=2), on_step=record)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.executed_steps, 2)
        self.assertEqual(self.backend.rows, [ROW, ROW])
        self.assertIs(self.backend.rows[0], ROW)
        self.assertEqual([x[2] for x in records], [{"step": 1}, {"step": 2}])

    async def test_rejects_wrong_binding_and_expiry_without_actions(self):
        for changes, code in (({"epoch": 0}, "epoch"), ({"episode_id": "wrong"}, "episode"),
                              ({"observation_seq": 5}, "observation"),
                              ({"model_id": "sha256:" + "b" * 64}, "model"),
                              ({"action_space_id": "sha256:" + "b" * 64}, "action_space"),
                              ({"deadline_monotonic_s": self.now}, "expired")):
            with self.subTest(changes=changes):
                result = await self.executor.execute(self.chunk(**changes))
                self.assertEqual((result.status, result.reason), ("rejected", code))
        self.assertEqual(self.backend.rows, [])

    async def test_all_rows_checked_even_beyond_permitted_prefix(self):
        invalid = (3.0,) + ROW[1:]
        result = await self.executor.execute(self.chunk(actions=(ROW, invalid), execute_prefix=1))
        self.assertEqual(result.reason, "range")
        self.assertEqual(self.backend.rows, [])

    async def test_duplicate_sequence_and_consumed_observation_rejected(self):
        packet = self.chunk()
        await self.executor.execute(packet)
        self.assertEqual((await self.executor.execute(packet)).reason, "replay")
        self.assertEqual((await self.executor.execute(replace(packet, chunk_seq=1))).reason, "observation")
        self.executor.observe(1)
        self.assertEqual((await self.executor.execute(replace(packet, chunk_seq=1, observation_seq=1))).status,
                         "completed")

    async def test_only_one_active_chunk_and_one_executor_owner(self):
        task = await self.block()
        result = await self.executor.execute(self.chunk(chunk_seq=1))
        self.assertEqual(result.reason, "owner")
        with self.assertRaises(ValueError):
            GovernedExecutor(self.backend, fixture_space(), MODEL)
        self.backend.release.set()
        await task

    async def test_cancel_before_first_step_invalidates_late_chunks(self):
        packet = self.chunk()
        signal = asyncio.Event()
        signal.set()
        result = await self.executor.execute(packet, cancelled=signal)
        self.assertEqual(result.status, "cancelled")
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertEqual(self.backend.rows, [])
        self.assertFalse(self.executor.ready)
        self.assertEqual((await self.executor.execute(replace(packet, chunk_seq=1))).reason, "epoch")

    async def test_cancel_during_step_stops_prefix_and_records_late_receipt(self):
        packet = self.chunk()
        signal = asyncio.Event()
        records = []
        async def record(index, row, receipt):
            records.append((index, row, receipt))
        self.backend.block_step = True
        self.backend.release.clear()
        task = asyncio.create_task(self.executor.execute(packet, cancelled=signal, on_step=record))
        await self.backend.started.wait()
        signal.set()
        result = await asyncio.wait_for(task, 1)
        self.assertEqual(result.status, "cancelled")
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertEqual(len(self.backend.rows), 1)
        self.assertEqual(result.executed_steps, 1)
        self.assertEqual(len(records), 1)
        self.assertEqual((await self.executor.execute(packet)).reason, "epoch")

    async def test_reset_invalidates_late_chunk_and_inflight_tail(self):
        old = self.chunk()
        task = await self.block()
        epoch = await self.executor.reset("next")
        result = await asyncio.wait_for(task, 1)
        self.assertEqual(result.reason, "epoch")
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertEqual(len(self.backend.rows), 1)
        self.executor.observe(0)
        self.assertEqual((await self.executor.execute(old)).reason, "epoch")
        new = self.chunk(episode_id="next", epoch=epoch)
        self.assertEqual((await self.executor.execute(new)).status, "completed")

    async def test_expiry_between_steps_stops_without_executing_tail(self):
        async def advance(index, row, receipt):
            self.now += 11.0
        result = await self.executor.execute(self.chunk(), on_step=advance)
        self.assertEqual(result.reason, "expired")
        self.assertEqual(len(self.backend.rows), 1)
        self.assertTrue(result.stop_ack.acknowledged)

    async def test_wall_clock_deadline_interrupts_a_pending_step(self):
        backend = Backend()
        executor = GovernedExecutor(backend, fixture_space(), MODEL, stop_timeout_s=0.05)
        await executor.reset("ep")
        executor.observe(0)
        backend.block_step = True
        backend.release.clear()
        packet = self.chunk(epoch=executor.epoch, deadline_monotonic_s=time.monotonic() + 0.02)
        result = await asyncio.wait_for(executor.execute(packet), 1)
        self.assertEqual(result.reason, "expired")
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertEqual(len(backend.rows), 1)

    async def test_native_terminal_receipt_ends_chunk_and_acknowledges_stop(self):
        original_step = self.backend.step
        async def terminal_step(row):
            receipt = await original_step(row)
            return {**receipt, "terminal": True, "terminated": True, "truncated": False}
        self.backend.step = terminal_step
        result = await self.executor.execute(self.chunk())
        self.assertEqual((result.status, result.reason), ("terminal", "native_terminal"))
        self.assertEqual(result.executed_steps, 1)
        self.assertEqual(len(self.backend.rows), 1)
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertFalse(self.executor.ready)

    async def test_missing_stop_ack_latches_closed(self):
        self.backend.ack = StopAck(True, False, "queue not cleared")
        ack = await self.executor.cancel()
        self.assertFalse(ack.acknowledged)
        self.assertFalse(self.executor.ready)
        with self.assertRaises(ContractError):
            await self.executor.reset("next")
        self.assertFalse(self.executor.ready)

    async def test_unsettled_step_cannot_resume_after_stop_ack(self):
        self.backend.stop_releases = False
        task = await self.block()
        ack = await self.executor.cancel()
        self.assertFalse(ack.acknowledged)
        result = await task
        self.assertEqual(result.uncertain_step, 0)
        self.assertIn("stop_unacknowledged", result.reason)
        with self.assertRaises(ContractError):
            await self.executor.reset("next")
        self.backend.release.set()
        await asyncio.sleep(0)
        await self.executor.reset("next")
        self.assertTrue(self.executor.ready)

    async def test_backend_error_and_recorder_failure_require_stop(self):
        self.backend.error = RuntimeError("fixture error")
        result = await self.executor.execute(self.chunk())
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertEqual(result.uncertain_step, 0)
        self.backend.error = None
        await self.executor.reset("ep")
        self.executor.observe(0)
        async def fail(index, row, receipt):
            raise OSError("record failed")
        result = await self.executor.execute(self.chunk(), on_step=fail)
        self.assertEqual(result.executed_steps, 1)
        self.assertTrue(result.stop_ack.acknowledged)
        self.assertEqual(len(self.backend.rows), 1)

    async def test_task_cancellation_stops_before_propagating(self):
        task = await self.block()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.executor.ready)
        self.assertFalse(self.executor.busy)
        self.assertGreaterEqual(self.backend.stops, 2)

    async def test_stop_timeout_is_bounded_and_pending_stop_blocks_reset(self):
        started = asyncio.Event()
        release = asyncio.Event()
        async def delayed_stop():
            started.set()
            await release.wait()
            return StopAck(True, True)
        self.backend.stop = delayed_stop
        ack = await asyncio.wait_for(self.executor.cancel(), 0.5)
        self.assertFalse(ack.acknowledged)
        with self.assertRaises(ContractError):
            await asyncio.wait_for(self.executor.reset("next"), 0.5)
        release.set()
        await asyncio.sleep(0)
        await self.executor.reset("next")
        self.assertTrue(self.executor.ready)


if __name__ == "__main__":
    unittest.main()
