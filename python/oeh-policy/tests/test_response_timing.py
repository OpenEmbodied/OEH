"""Operational time hints are snapshots, never a cancellation or Memory clock."""
import json
from types import SimpleNamespace

import pytest

from oeh_policy.context import response_timing
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import TeacherBrain
from test_task_tree_runtime import make_runtime, packet, RecordingClient, ensure_tree


def timed(runtime):
    runtime.cfg['review'].update(call_seconds=90, hold_reserve_s=12)
    runtime.cfg['review']['teacher']['request_timeout_s'] = 150 if runtime.cfg['review'].get('llm_token_budget') else None
    runtime.review_response_target = 178.
    runtime.gate = SimpleNamespace(deadline=1000.)
    return runtime


def test_remaining_uses_elapsed_preparation_not_native_rpc_or_model_duration(tmp_path):
    r = timed(make_runtime(tmp_path))
    assert response_timing.model_view(r, now=120) == {
        'action_reply_target_remaining_s': 58., 'runtime_wall_remaining_s': 880.,
        'model_turn_timeout_s': None}
    assert response_timing.model_view(r, now=800)['action_reply_target_remaining_s'] == 0
    r.review_response_target = None
    assert response_timing.model_view(r, now=800)['action_reply_target_remaining_s'] is None
    r.gate.deadline = float('inf')
    assert response_timing.model_view(r, now=800)['runtime_wall_remaining_s'] is None
    r.cfg['review']['teacher']['request_timeout_s'] = 150
    assert response_timing.model_view(r, now=800)['model_turn_timeout_s'] == 150
    r.contract.benchmark = 'libero'
    assert response_timing.model_view(r, now=800) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('fail', [False, True])
async def test_real_action_window_clears_on_return_and_failure(monkeypatch, fail):
    r = SimpleNamespace(cfg={'review': {'call_seconds': 90, 'hold_reserve_s': 12}})
    async def work(runtime, started):
        # runtime computes started + call_seconds - hold_reserve_s; on some monotonic readings that sum rounds
        # differently from started + 78 (941.650508478: 1019.6505084780001 vs 1019.650508478)
        assert runtime.review_response_target == pytest.approx(started + 78)
        if fail:
            raise RuntimeError('real error')
        return ['hold']
    monkeypatch.setattr(Runtime, '_review_get_action_window', work)
    if fail:
        with pytest.raises(RuntimeError, match='real error'):
            await Runtime._review_get_action(r)
    else:
        assert await Runtime._review_get_action(r) == ['hold']
    assert r.review_response_target is None


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('budget', [False, True])
async def test_actual_memory_input_has_fresh_hint_without_extra_call(tmp_path, monkeypatch, bounded, budget):
    r = timed(make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget))
    ensure_tree(r, packet())
    now = [120.]
    monkeypatch.setattr(response_timing, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    client = RecordingClient()
    brain = TeacherBrain(r, client=client)
    for stamp, remaining in [(120., 58.), (200., 0.)]:
        now[0] = stamp
        await brain._call(packet())
        items = [json.loads(x['text']) for x in client.bodies[-1]['input']
                 if x.get('type') == 'text' and x['text'].startswith('{')]
        states = [x['state_context'] for x in items if 'state_context' in x]
        assert states[-1]['response_timing']['action_reply_target_remaining_s'] == remaining
        assert states[-1]['framework_context']['sim_time_s'] == 1.
    assert len(client.bodies) == 2
    assert brain.prompt.count('response_timing is an advisory wall-time snapshot') == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded', [False, True])
async def test_reset_seed_keeps_frozen_timing_and_confirms_without_new_calls(tmp_path, monkeypatch, bounded):
    from test_stage_reset_policy import setup, ready, control
    r, p, client, _ = setup(tmp_path, bounded=bounded)
    timed(r)
    now = [120.]
    monkeypatch.setattr(response_timing, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    brain = TeacherBrain(r, client=client)
    c, cid = await ready(brain, p)
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    frozen = json.dumps(c.materialize(c.stage_seed['body']), sort_keys=True)
    assert 'response_timing' in frozen
    now[0] = 800.
    await brain._call(p)
    assert not c.awaiting_delivery and c.thread_id == 'new'
    assert json.dumps(client.bodies[-1], sort_keys=True) == frozen
    assert len(client.bodies) == 3
