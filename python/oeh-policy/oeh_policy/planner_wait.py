"""Negotiated transport polling; a waiting reply is never a native robot row.

The public evaluator and its OpenWAM episode loop stay authoritative. Only the
OEH client proxy consumes this protocol, before that loop sees a response.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import math
import threading
import time

PROTOCOL = 'oeh.planner-wait.v1'


def enabled(cfg):
    return cfg.get('mode') == 'planner' and bool(cfg.get('review', {}).get('idle_wait'))


def validate_config(cfg):
    settings = cfg.get('review', {}).get('idle_wait')
    if settings is None:
        return
    if (cfg.get('mode') != 'planner' or cfg.get('benchmark', 'robodojo') != 'robodojo'
            or cfg['review'].get('teacher', {}).get('channel', 'python') != 'python'
            or cfg['review'].get('schedule', 'every_chunk') != 'every_chunk'):
        raise ValueError('review.idle_wait requires RoboDojo planner with the Python teacher')
    if (not isinstance(settings, dict) or 'poll_seconds' not in settings
            or set(settings) - {'protocol', 'poll_seconds'}
            or settings.get('protocol', PROTOCOL) != PROTOCOL):
        raise ValueError('invalid review.idle_wait protocol/settings')
    seconds = settings.get('poll_seconds', 20)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not .01 <= seconds <= 30:
        raise ValueError('review.idle_wait.poll_seconds must be in [0.01,30]')
    cfg['review']['idle_wait'] = {'protocol': PROTOCOL, 'poll_seconds': seconds}


def identity(runtime):
    return {'protocol': PROTOCOL,
            'poll_seconds': runtime.cfg['review']['idle_wait']['poll_seconds'],
            'episode_id': runtime.episode_id}


def ready(model, obs):
    """Client capability acknowledgement, before the first public observation."""
    model._planner_wait_confirmed = False
    runtime = model.runtime
    if (not enabled(model.cfg) or runtime is None or model.loop.is_closed()
            or getattr(runtime, 'closed', False) or runtime.observation is not None or runtime.gate.stopped):
        raise ValueError('planner wait negotiation requires an enabled fresh episode')
    expected = {'protocol': PROTOCOL, 'episode_id': runtime.episode_id,
                'configuration_sha256': runtime.identity['configuration_sha256']}
    if obs != expected:
        raise ValueError('planner wait client/server identity mismatch')
    model._planner_wait_confirmed = True
    from .context.provider_reconstruction import enabled as reconstruction_enabled
    if reconstruction_enabled(model.cfg):
        runtime.provider_reconstruction_wait_confirmed = True
    return {**expected, 'ready': True}


def response(model):
    runtime = model.runtime
    return [{'oeh_control': {'protocol': PROTOCOL, 'state': 'waiting',
             'episode_id': runtime.episode_id,
             'configuration_sha256': runtime.identity['configuration_sha256'],
             'native_step': runtime.gate.step}}]


def _check_open(model):
    if model.loop.is_closed() or getattr(model.runtime, 'closed', False) or model.runtime.gate.stopped:
        raise RuntimeError('planner wait episode has closed')


def poll(model):
    """Poll one persistent decision future without restarting or cancelling it."""
    if not getattr(model, '_planner_wait_confirmed', False):
        raise RuntimeError('planner wait requires the companion client handshake before get_action')
    _check_open(model)
    lock = model._planner_wait_lock
    if not lock.acquire(blocking=False):
        raise RuntimeError('concurrent get_action polls are not allowed')
    try:
        future = getattr(model, '_planner_wait_future', None)
        if future is None:
            future = asyncio.run_coroutine_threadsafe(model.runtime.get_action(), model.loop)
            model._planner_wait_future = future
        try:
            result = future.result(timeout=model.cfg['review']['idle_wait']['poll_seconds'])
        except concurrent.futures.TimeoutError:
            # A coroutine can itself fail with TimeoutError. That is a real
            # failure, never a transport wait or permission to resubmit it.
            if future.done():
                model._planner_wait_future = None
                result = future.result()
                _check_open(model)
                return result
            _check_open(model)
            return response(model)
        except BaseException:
            model._planner_wait_future = None
            raise
        model._planner_wait_future = None
        _check_open(model)
        return result
    finally:
        lock.release()


def initialize(model):
    model._planner_wait_confirmed = False
    model._planner_wait_future = None
    model._planner_wait_lock = threading.Lock()


def cancel(model):
    future = getattr(model, '_planner_wait_future', None)
    if future is not None and not future.done():
        future.cancel()
    model._planner_wait_future = None
    model._planner_wait_confirmed = False


class WaitAwareClient:
    """Consume only confirmed wait replies; never retry exceptions or motion."""
    def __init__(self, source, *, control, log):
        self.source, self.control, self.log = source, control, log
        self.expected = None

    def __getattr__(self, name):
        return getattr(self.source, name)

    def call(self, *args, **kwargs):
        method = kwargs.get('func_name') or (args[0] if args else None)
        if method == 'reset':
            # Unknown reset delivery cannot retain a preceding capability.
            self.expected = None
        result = self.source.call(*args, **kwargs)
        if method == 'reset':
            info = result.get('planner_wait') if isinstance(result, dict) else None
            if info is not None:
                if (not isinstance(info, dict) or set(info) != {'protocol', 'poll_seconds', 'episode_id'}
                        or info['protocol'] != PROTOCOL
                        or type(info['poll_seconds']) not in (int, float)
                        or not math.isfinite(info['poll_seconds']) or not .01 <= info['poll_seconds'] <= 30
                        or not isinstance(info['episode_id'], str) or not info['episode_id']
                        or not isinstance(result.get('configuration_sha256'), str)
                        or len(result['configuration_sha256']) != 64
                        or any(c not in '0123456789abcdef' for c in result['configuration_sha256'])):
                    raise ValueError('invalid planner wait server identity')
                expected = {'protocol': PROTOCOL, 'episode_id': info['episode_id'],
                            'configuration_sha256': result['configuration_sha256']}
                confirmed = self.control.call(func_name='planner_wait_ready', obs=expected)
                if (not isinstance(confirmed, dict) or type(confirmed.get('ready')) is not bool
                        or confirmed != {**expected, 'ready': True}):
                    raise ValueError('planner wait handshake was not confirmed')
                self.expected = expected
                self.log.append('planner_wait_negotiated', {**expected, 'poll_seconds': info['poll_seconds']})
            return result
        if method != 'get_action':
            return result
        polls = 0
        while self._waiting(result):
            polls += 1
            self.log.append('planner_wait_poll', {**result[0]['oeh_control'], 'poll': polls,
                                                 'native_rows': 0, 'llm_calls': 0})
            # A complete, authenticated control response is the sole reason
            # to call again. An RPC exception propagates without retry.
            time.sleep(.01)  # Bound CPU use even if a faulty peer replies immediately.
            result = self.source.call(*args, **kwargs)
        return result

    def _waiting(self, result):
        marker = isinstance(result, dict) and 'oeh_control' in result
        marker = marker or isinstance(result, (list, tuple)) and any(
            isinstance(row, dict) and 'oeh_control' in row for row in result)
        if not marker:
            return False
        if (self.expected is None or not isinstance(result, (list, tuple)) or len(result) != 1
                or not isinstance(result[0], dict) or set(result[0]) != {'oeh_control'}):
            raise ValueError('unnegotiated or malformed planner wait response')
        value = result[0]['oeh_control']
        if (not isinstance(value, dict) or set(value) != set(self.expected) | {'state', 'native_step'}
                or any(value.get(k) != v for k, v in self.expected.items())
                or value.get('state') != 'waiting' or type(value.get('native_step')) is not int
                or value['native_step'] < 0):
            raise ValueError('planner wait response identity/state mismatch')
        return True
