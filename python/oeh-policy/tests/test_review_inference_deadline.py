"""A stuck shared inference must fail inside review's own budget, without replay."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from oeh_policy.openwam_protocol import ProtocolPolicyClient, SharedTransportError
from oeh_policy.runtime import Runtime


@pytest.mark.asyncio
@pytest.mark.parametrize('broken_transport', [False, True])
async def test_review_candidate_has_a_transport_deadline_and_never_retries(broken_transport):
    events, stops, limits, calls = [], [], [], []
    def chunk(backend):
        calls.append(1)
        if broken_transport:
            raise SharedTransportError('connection closed')
        time.sleep(.2)
        return []
    runtime = SimpleNamespace(cfg={'model_id':'fixture','review':{'call_seconds':.05,'hold_reserve_s':.01},
        'stmem':{'perception_seconds':.01}},review=SimpleNamespace(),backend_input_sha256='a'*64,
        backend=SimpleNamespace(set_request_timeout=limits.append),
        contract=SimpleNamespace(review_chunk=chunk),gate=SimpleNamespace(stop=stops.append),
        emit=lambda kind,payload:events.append((kind,payload)))
    start = time.monotonic()
    with pytest.raises(SharedTransportError if broken_transport else TimeoutError):
        await Runtime._review_candidate(runtime)
    assert time.monotonic()-start < .15
    # Perception already committed at update_obs; inference retains its own deadline.
    assert calls == [1] and limits == [pytest.approx(.04)]
    assert stops == ['vla_failed']
    failure = next(payload for kind,payload in events if kind == 'shared_openwam_failure')
    assert failure['replayed'] is False and failure['timeout_s'] == pytest.approx(.04)
    assert not any(kind == 'action_executed' for kind,_ in events)


def test_shared_receive_timeout_is_reported_as_transport_failure_without_resend():
    calls=[]
    class Connection:
        def send(self, raw):calls.append('send')
        def recv(self, timeout):
            calls.append(timeout)
            raise TimeoutError('no response')
    client=ProtocolPolicyClient.__new__(ProtocolPolicyClient)
    client._connection=Connection();client._lock=threading.Lock()
    client.set_request_timeout(.03)
    with pytest.raises(SharedTransportError,match='TimeoutError'):
        client._ask({'type':'chunk'})
    assert calls == ['send',.03]


@pytest.mark.asyncio
async def test_blocked_send_is_aborted_before_serving_timing_takes_the_request_lock():
    lock,release=threading.Lock(),threading.Event()
    events=[]
    def chunk(backend):
        with lock:release.wait(1)
        return []
    def timing():
        with lock:return {'calls':0}
    backend=SimpleNamespace(set_request_timeout=lambda _:None,abort_inference=release.set,
                            take_serving_timing=timing)
    runtime=SimpleNamespace(cfg={'model_id':'fixture','review':{'call_seconds':.05,'hold_reserve_s':.01}},
        review=SimpleNamespace(),backend_input_sha256='a'*64,backend=backend,
        contract=SimpleNamespace(review_chunk=chunk),gate=SimpleNamespace(stop=lambda _:None),
        emit=lambda kind,payload:events.append(kind))
    start=time.monotonic()
    with pytest.raises(TimeoutError):await Runtime._review_candidate(runtime)
    assert time.monotonic()-start < .15 and release.is_set()
    assert 'shared_openwam_failure' in events


def _packet_runtime(observe,candidate,woken):
    async def wake(request_id,truncated,spatial=None):
        woken.append((request_id,truncated))
    return SimpleNamespace(cfg={'mode':'review'},stmem=SimpleNamespace(observe=observe),_review_candidate=candidate,_review_wake=wake)


@pytest.mark.asyncio
async def test_review_boundary_never_triggers_perception():
    from unittest.mock import AsyncMock
    observe=AsyncMock(side_effect=AssertionError('perception must run at native update_obs'))
    woken=[]
    async def candidate():return 'request',None
    await Runtime._review_packet(_packet_runtime(observe,candidate,woken))
    observe.assert_not_called()
    assert woken==[('request',None)]


@pytest.mark.asyncio
async def test_failed_inference_does_not_own_or_cancel_frame_perception():
    from unittest.mock import AsyncMock
    observe=AsyncMock();woken=[]
    async def candidate():raise TimeoutError('shared OpenWAM')
    with pytest.raises(TimeoutError):await Runtime._review_packet(_packet_runtime(observe,candidate,woken))
    observe.assert_not_called()
    assert woken==[]


# -- shared session recovery (plan B, 2026-11-03) -------------------------------------------------------------------

def _recovering_runtime(events, chunk, recover, *, delays=(0.01,), limit=3):
    from types import SimpleNamespace as NS
    review = NS(transport_retries=0, recovery=None)
    cfg = {'model_id': 'fixture', 'review': {'call_seconds': .05, 'hold_reserve_s': .01,
                                             'shared_retry_delays_s': list(delays), 'shared_retry_limit': limit}}
    runtime = NS(cfg=cfg, review=review, backend_input_sha256='a' * 64, _record_action_memory=lambda *a, **k: None,
                 backend=NS(set_request_timeout=lambda _: None, recover_session=recover),
                 contract=NS(review_chunk=chunk), gate=NS(stop=lambda why: events.append(('stop', why)), step=7),
                 emit=lambda kind, payload: events.append((kind, payload)))
    return runtime


@pytest.mark.asyncio
async def test_a_transport_failure_holds_recovers_and_resends_the_next_decision():
    from oeh_policy.runtime import SharedInferencePending
    events, calls, recovered = [], [], []
    def chunk(backend):
        calls.append(1)
        if len(calls) == 1:
            raise SharedTransportError('connection closed')
        return []
    def recover():
        recovered.append(1)
        return {'mode': 'released', 'address': 'ws://127.0.0.1:1'}
    runtime = _recovering_runtime(events, chunk, recover)
    with pytest.raises(SharedInferencePending):  # this call holds; nothing is replayed inside the client
        await Runtime._review_candidate(runtime)
    retry = next(p for k, p in events if k == 'shared_openwam_retry')
    assert retry['attempt'] == 1 and retry['of'] == 3 and retry['delay_s'] == pytest.approx(.01)
    assert not any(k in ('shared_openwam_failure', 'stop') for k, _ in events)
    while not runtime.review.recovery.done():  # the background re-lease
        await asyncio.sleep(.01)
    assert recovered == [1] and any(k == 'shared_openwam_recovered' for k, _ in events)
    with pytest.raises(ValueError, match='frozen horizon'):  # the fixture chunk is empty: inference ran again
        await Runtime._review_candidate(runtime)
    assert calls == [1, 1] and runtime.review.recovery is None and runtime.review.transport_retries == 1


@pytest.mark.asyncio
async def test_a_recovery_in_progress_holds_without_a_new_cycle():
    from oeh_policy.runtime import SharedInferencePending
    events, started = [], threading.Event()
    def chunk(backend):
        raise SharedTransportError('connection closed')
    def recover():
        started.set(); time.sleep(.2); return {}
    runtime = _recovering_runtime(events, chunk, recover, delays=(0,))
    with pytest.raises(SharedInferencePending):
        await Runtime._review_candidate(runtime)
    await asyncio.sleep(.03)
    with pytest.raises(SharedInferencePending, match='in progress'):
        await Runtime._review_candidate(runtime)
    assert runtime.review.transport_retries == 1
    assert sum(k == 'shared_openwam_retry' for k, _ in events) == 1
    runtime.review.recovery.cancel()


@pytest.mark.asyncio
async def test_the_fourth_failure_ends_the_attempt_as_infrastructure():
    from oeh_policy.runtime import SharedInferencePending
    events = []
    def chunk(backend):
        raise SharedTransportError('connection closed')
    def recover():
        return {'mode': 'reconnected'}
    runtime = _recovering_runtime(events, chunk, recover)
    for attempt in (1, 2, 3):
        with pytest.raises(SharedInferencePending):
            await Runtime._review_candidate(runtime)
        while not runtime.review.recovery.done():
            await asyncio.sleep(.01)
    with pytest.raises(SharedTransportError):
        await Runtime._review_candidate(runtime)
    failure = next(p for k, p in events if k == 'shared_openwam_failure')
    assert failure['retries'] == 3 and ('stop', 'vla_failed') in events
    assert [p['attempt'] for k, p in events if k == 'shared_openwam_retry'] == [1, 2, 3]
    assert [p['delay_s'] for k, p in events if k == 'shared_openwam_retry'] == [.01, .01, .01]


@pytest.mark.asyncio
async def test_a_failed_recovery_counts_as_a_cycle():
    from oeh_policy.runtime import SharedInferencePending
    events = []
    def chunk(backend):
        raise SharedTransportError('connection closed')
    def recover():
        raise RuntimeError('no instance leased a session')
    runtime = _recovering_runtime(events, chunk, recover, limit=2)
    with pytest.raises(SharedInferencePending):
        await Runtime._review_candidate(runtime)
    while not runtime.review.recovery.done():
        await asyncio.sleep(.01)
    assert any(k == 'shared_openwam_recovery_failed' for k, _ in events)
    with pytest.raises(SharedInferencePending):  # the failed recovery starts cycle 2 before any inference
        await Runtime._review_candidate(runtime)
    while not runtime.review.recovery.done():
        await asyncio.sleep(.01)
    with pytest.raises(SharedTransportError, match='could not be recovered'):
        await Runtime._review_candidate(runtime)
    assert runtime.review.transport_retries == 2 and ('stop', 'vla_failed') in events


def test_a_backend_without_recovery_keeps_the_old_failure_path():
    from types import SimpleNamespace as NS
    events = []
    runtime = NS(cfg={'review': {}}, review=NS(transport_retries=0), backend=NS(), gate=NS(step=0),
                 emit=lambda k, p: events.append(k))
    assert Runtime._shared_retry_start(runtime, 'vla:x', 'SharedTransportError', 1.0) is False
    assert events == []


# -- hold accounting for the Codex damage rule (2026-11-03) -----------------------------------------------------------

def _accounting_runtime(retry_state=None, failed_calls=0, timeouts=0, longest=0.0, failed=()):
    from types import SimpleNamespace as NS
    review = NS(holds_first_attempt=0, holds_retry_phase=0, holds_shared_recovery=0, failed={k: 'x' for k in failed})
    client = NS(retry_state=retry_state, timeouts=timeouts, max_attempt_seconds=longest)
    return NS(review=review, teacher=NS(client=client, failed_calls=failed_calls))


def test_hold_rows_are_counted_by_phase_and_only_retry_phase_holds_damage():
    runtime = _accounting_runtime()
    teacher_wait = 'teacher decision not ready within the call budget'
    assert Runtime._hold_accounting(runtime, teacher_wait) == {'cause': 'teacher_wait', 'retry_phase': False}
    runtime.teacher.client.retry_state = {'since': time.monotonic() - 1, 'attempt': 1, 'why': 'timeout'}
    marked = Runtime._hold_accounting(runtime, teacher_wait)
    assert marked['retry_phase'] and marked['retry_why'] == 'timeout' and marked['retry_s'] >= 1
    assert Runtime._hold_accounting(runtime, 'shared OpenWAM session recovering: recovery 1 in progress') == {
        'cause': 'shared_openwam_recovery', 'retry_phase': False}
    assert Runtime._hold_accounting(runtime, 'harness hold: no admissible student rows')['cause'] == 'other'
    state = runtime.review
    assert (state.holds_first_attempt, state.holds_retry_phase, state.holds_shared_recovery) == (1, 1, 1)
    accounting = Runtime._retry_accounting(runtime)
    assert accounting['holds_retry_phase'] == 1 and accounting['codex_damaged'] is False
    for _ in range(2):
        Runtime._hold_accounting(runtime, teacher_wait)
    assert Runtime._retry_accounting(runtime)['codex_damaged'] is True  # three retry-phase holds
    assert Runtime._retry_accounting(_accounting_runtime(failed=('p1',)))['codex_damaged'] is True
    # a call that failed once and succeeded on another login in time is not damage (overseer, 2026-11-03 18:5x)
    assert Runtime._retry_accounting(_accounting_runtime(failed_calls=1))['codex_damaged'] is False
    first_attempt_only = _accounting_runtime()
    for _ in range(5):
        Runtime._hold_accounting(first_attempt_only, teacher_wait)
    accounting = Runtime._retry_accounting(first_attempt_only)
    assert accounting['holds_first_attempt'] == 5 and accounting['codex_damaged'] is False


def test_retry_accounting_reads_timeouts_and_the_longest_attempt_and_survives_other_channels():
    accounting = Runtime._retry_accounting(_accounting_runtime(timeouts=2, longest=151.2, failed=('a',)))
    assert (accounting['teacher_timeouts'], accounting['max_attempt_seconds'], accounting['failed_decisions']) == (2, 151.2, 1)
    from types import SimpleNamespace as NS
    bare = NS(review=NS(failed={}), teacher=None)  # the brain channel: no python client
    assert Runtime._retry_accounting(bare)['codex_damaged'] is False
    assert Runtime._hold_accounting(NS(review=NS(holds_first_attempt=0, holds_retry_phase=0, holds_shared_recovery=0),
                                       teacher=None), 'teacher decision not ready within the call budget') == {
        'cause': 'teacher_wait', 'retry_phase': False}
