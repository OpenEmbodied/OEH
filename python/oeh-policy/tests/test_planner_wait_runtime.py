"""Idle polling preserves one decision, motion ownership and existing budgets."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from oeh_policy import planner_wait
from oeh_policy.model import Model
from oeh_policy.runtime import Runtime
from test_codex_unbounded_runtime import waiting_runtime


@pytest.fixture
def polling_model():
    loop = asyncio.new_event_loop()
    started = threading.Event()
    def run():
        asyncio.set_event_loop(loop)
        started.set()
        loop.run_forever()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert started.wait(1)
    release = asyncio.Event()
    calls = []
    gate = SimpleNamespace(step=0, pending=None, stopped=False)
    async def get_action():
        if gate.pending is not None:
            raise RuntimeError('pending execution cannot be replayed')
        calls.append('decision')
        await release.wait()
        gate.pending = [{'real': 'motion'}]
        return gate.pending
    model = Model.__new__(Model)
    model.loop = loop
    model.cfg = {'mode': 'planner', 'review': {'idle_wait': {'protocol': planner_wait.PROTOCOL,
                                                          'poll_seconds': .01}}}
    model.runtime = SimpleNamespace(get_action=get_action, gate=gate, observation=None,
        identity={'configuration_sha256': 'a'*64}, episode_id='episode')
    planner_wait.initialize(model)
    expected = {'protocol': planner_wait.PROTOCOL, 'episode_id': 'episode',
                'configuration_sha256': 'a'*64}
    assert model.planner_wait_ready(expected) == {**expected, 'ready': True}
    try:
        yield model, release, calls
    finally:
        planner_wait.cancel(model)
        async def settle():
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        asyncio.run_coroutine_threadsafe(settle(), loop).result(timeout=2)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        assert not thread.is_alive()
        loop.close()


def test_repeated_polls_keep_one_future_then_deliver_motion_once(polling_model):
    model, release, calls = polling_model
    first = model.get_action()
    future = model._planner_wait_future
    assert first == planner_wait.response(model)
    assert model.get_action() == first
    assert model._planner_wait_future is future and calls == ['decision']
    assert not future.done() and model.runtime.gate.step == 0
    model.loop.call_soon_threadsafe(release.set)
    assert model.get_action() == [{'real': 'motion'}]
    assert model._planner_wait_future is None
    with pytest.raises(RuntimeError, match='cannot be replayed'):
        model.get_action()
    assert calls == ['decision']


def test_concurrent_polls_cannot_claim_the_same_rows_twice(polling_model):
    model, release, calls = polling_model
    model.cfg['review']['idle_wait']['poll_seconds'] = .5
    with ThreadPoolExecutor(max_workers=1) as workers:
        first = workers.submit(model.get_action)
        deadline = time.monotonic() + 1
        while not model._planner_wait_lock.locked() and time.monotonic() < deadline:
            time.sleep(.001)
        assert model._planner_wait_lock.locked()
        with pytest.raises(RuntimeError, match='concurrent'):
            model.get_action()
        model.loop.call_soon_threadsafe(release.set)
        assert first.result(timeout=1) == [{'real': 'motion'}]
    assert calls == ['decision']


@pytest.mark.parametrize('error', [TimeoutError('upstream timed out'), RuntimeError('delivery unknown')])
def test_real_coroutine_errors_are_not_waits_or_retries(polling_model, error):
    model, _, calls = polling_model
    async def fail():
        calls.append('failed')
        raise error
    model.runtime.get_action = fail
    with pytest.raises(type(error), match=str(error)):
        model.get_action()
    assert calls == ['failed'] and model._planner_wait_future is None


def test_cancel_clears_pending_future_without_creating_a_new_decision(polling_model):
    model, _, calls = polling_model
    model.get_action()
    future = model._planner_wait_future
    planner_wait.cancel(model)
    assert future.cancelled() and model._planner_wait_future is None
    assert model.runtime.gate.pending is None and calls == ['decision']
    with pytest.raises(RuntimeError, match='handshake'):
        model.get_action()


def test_missing_or_wrong_handshake_fails_before_any_decision(polling_model):
    model, _, calls = polling_model
    planner_wait.initialize(model)
    with pytest.raises(RuntimeError, match='handshake'):
        model.get_action()
    with pytest.raises(ValueError, match='identity'):
        model.planner_wait_ready({'protocol': planner_wait.PROTOCOL})
    assert calls == []
    model.runtime.observation = {'state': 'already started'}
    with pytest.raises(ValueError, match='fresh episode'):
        model.planner_wait_ready({})


def wait_runtime():
    current = waiting_runtime(None)
    current.cfg.update(mode='planner', native_step_limit=50)
    current.cfg['review']['idle_wait'] = {'protocol': planner_wait.PROTOCOL, 'poll_seconds': .01}
    current.gate = SimpleNamespace(step=7, stopped=False, deadline=None, stop=Mock())
    return current


@pytest.mark.asyncio
async def test_runtime_wait_window_survives_old_deadline_without_a_hold_or_refresh():
    current = wait_runtime()
    packet = current.review.packet
    task = asyncio.create_task(Runtime._review_get_action(current))
    await asyncio.wait_for(current.review.window.wait(), 1)
    await asyncio.sleep(.03)  # More than the fixture's original .001s hold boundary.
    assert not task.done() and current.review_response_target is None
    assert current.review.packet is packet and current.gate.step == 7
    current._review_harness.assert_not_awaited()
    current.get_action.assert_not_awaited()
    current.review.ready.set_result(['real rows'])
    assert await task == ['real rows'] and current.calls == 1
    assert not current.review.window.is_set() and current.review.ready is None


@pytest.mark.asyncio
async def test_wait_window_cancellation_clears_dispatch_window_without_motion():
    current = wait_runtime()
    task = asyncio.create_task(Runtime._review_get_action(current))
    await asyncio.wait_for(current.review.window.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert current.review.ready is None and not current.review.window.is_set()
    current._review_harness.assert_not_awaited()
    assert current.calls == 0 and current.gate.step == 7


@pytest.mark.asyncio
async def test_configured_wall_can_expire_after_the_wait_window_opens():
    current = wait_runtime()
    current.gate.deadline = time.monotonic() + .02
    with pytest.raises(RuntimeError, match='budget exhausted'):
        await asyncio.wait_for(Runtime._review_get_action(current), 1)
    current.gate.stop.assert_called_once_with('budget_exhausted')
    assert current.review.ready is None and not current.review.window.is_set()
    current._review_harness.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('when', ['before_admission', 'during_admission'])
async def test_close_refuses_the_final_native_boundary_before_or_after_kernel_rpc(when):
    current = SimpleNamespace(closed=when == 'before_admission',
        plugin=SimpleNamespace(disposed=threading.Event()), kernel=SimpleNamespace(returncode=None),
        gate=SimpleNamespace(before=Mock(), stop=Mock()), llm_budget=None)
    async def status(*args):
        current.closed = True
        return {'fsm': 'ACTING'}
    current.client = SimpleNamespace(call=AsyncMock(side_effect=status))
    with pytest.raises(RuntimeError, match='closing|closed'):
        await Runtime.before_action(current, {'target': 'never submitted'})
    current.gate.before.assert_not_called()
    if when == 'before_admission':
        current.client.call.assert_not_awaited()
    else:
        current.client.call.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('when', ['before_decision', 'during_turn_end'])
async def test_close_cannot_start_another_packet_or_llm_turn(when):
    ended = asyncio.get_running_loop().create_future()
    current = SimpleNamespace(closed=when == 'before_decision', llm_budget=None,
        observation={'public': 'state'}, gate=SimpleNamespace(pending=None, stopped=False),
        turn_ended=ended, cfg={'decision_seconds': 1}, _review_get_action=AsyncMock())
    task = asyncio.create_task(Runtime.get_action(current))
    if when == 'during_turn_end':
        await asyncio.sleep(0)
        assert not task.done()
        current.closed = True
        ended.set_result(None)
    with pytest.raises(RuntimeError, match='closing|closed'):
        await task
    current._review_get_action.assert_not_awaited()


def test_unclaimed_waiting_decision_refuses_an_extra_observation(polling_model):
    model, _, _ = polling_model
    model.runtime.update_obs = AsyncMock()
    model.get_action()
    with pytest.raises(RuntimeError, match='pending planner decision'):
        model.update_obs({'new': 'observation'})
    model.runtime.update_obs.assert_not_awaited()


def test_real_config_identity_and_compiler_distinguish_poll_and_model_bounds(
        tmp_path, config, backend, monkeypatch):
    from oeh_policy import stmem_runtime
    from oeh_policy.context.response_timing import model_view
    from oeh_eval.matrix_emit import model_call_seconds
    from test_review_mode import review_config
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    kernel = tmp_path / 'kernel'; kernel.write_text('identity only')
    cfg.update(mode='planner', kernel=str(kernel),
        stmem={**{key: '/fixture' for key in ('python', 'da3_checkpoint', 'sam3_checkpoint', 'calibration_file')},
               'labels': ['object'], 'perception_seconds': .5})
    cfg['review']['idle_wait'] = {'poll_seconds': 20}
    monkeypatch.setattr(stmem_runtime, 'SpatialWorkerClient', lambda _: SimpleNamespace())
    current = Runtime(cfg, backend)
    assert current.identity['planner_wait'] == planner_wait.identity(current)
    assert current.cfg['review']['call_seconds'] == 3  # Existing WAM bounds retain their setting.
    model = Model.__new__(Model);model.cfg = current.cfg;model.runtime = current
    assert model._timeout() == model_call_seconds(current.cfg) == 35
    timing = model_view(current)
    assert timing['native_poll_seconds'] == 20 and timing['native_idle_policy'] == 'non_actuating_wait'
    assert timing['action_reply_target_remaining_s'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('boundary', ['wall', 'native', 'closed', 'token'])
async def test_existing_budget_fatal_and_close_guards_survive_continuous_wait(boundary):
    current = wait_runtime()
    if boundary == 'wall':
        current.gate.deadline = time.monotonic() - 1
    elif boundary == 'native':
        current.gate.step = current.cfg['native_step_limit']
    elif boundary == 'closed':
        current.gate.stopped = True
    else:
        current._review_fatal_check = Mock(side_effect=[None, RuntimeError('existing token budget')])
    with pytest.raises(RuntimeError, match='budget|closed'):
        await Runtime._review_get_action(current)
    assert current.review.ready is None and not current.review.window.is_set()
    current._review_harness.assert_not_awaited()
    if boundary in {'wall', 'native'}:
        current.gate.stop.assert_called_once_with('budget_exhausted')


@pytest.mark.parametrize('settings', [{}, {'poll_seconds': 0}, {'poll_seconds': float('nan')},
    {'poll_seconds': 31}, {'poll_seconds': True}, {'poll_seconds': 20, 'extra': 1},
    {'poll_seconds': 20, 'protocol': 'other'}])
def test_invalid_wait_settings_cannot_silently_enable_polling(settings):
    with pytest.raises(ValueError):
        planner_wait.validate_config({'mode': 'planner', 'review': {'idle_wait': settings}})


@pytest.mark.parametrize('mode,benchmark,channel,schedule', [
    ('review-stmem', 'robodojo', 'python', 'every_chunk'),
    ('planner', 'robotwin', 'python', 'every_chunk'),
    ('planner', 'robodojo', 'brain', 'every_chunk'),
    ('planner', 'robodojo', 'python', 'on_stall')])
def test_wait_protocol_is_scoped_to_supported_mode_and_client(mode, benchmark, channel, schedule):
    cfg = {'mode': mode, 'benchmark': benchmark, 'review': {'idle_wait': {'poll_seconds': 20},
              'teacher': {'channel': channel}, 'schedule': schedule}}
    with pytest.raises(ValueError):
        planner_wait.validate_config(cfg)
