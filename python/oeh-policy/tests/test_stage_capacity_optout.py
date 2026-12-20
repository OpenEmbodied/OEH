"""Explicitly disable only local hard refusals; preserve real staged-reset protocol."""
import json
from types import SimpleNamespace

import pytest

from oeh_policy.context.config import reset_settings
from oeh_policy.context.reset_capacity import estimate
from oeh_policy.teacher import TeacherFatal
from test_stage_reset_policy import setup, ready, control


def config(**changes):
    return {'api': 'codex_app_server', 'max_attempts': 1,
            'input_context': {'enforce_budget': False},
            'context_policy': {'policy': 'reset-policy', 'input_limit': 120000, 'soft_ratio': .7,
                               'reserve_tokens': 12000, **changes}}


def test_default_hard_guard_and_reference_soft_limit_unchanged():
    default = reset_settings(config())
    disabled = reset_settings(config(enforce_budget=False))
    assert default['enforce_budget'] is True and disabled['enforce_budget'] is False
    assert default['hard_limit'] == disabled['hard_limit'] == 120000
    assert default['soft_limit'] == disabled['soft_limit'] == 84000
    assert default['reserve_tokens'] == disabled['reserve_tokens'] == 12000


@pytest.mark.parametrize('value', [None, 0, 1, 'false', [], {}])
def test_optout_requires_exact_bool(value):
    with pytest.raises(ValueError, match='must be boolean'):
        reset_settings(config(enforce_budget=value))


@pytest.mark.asyncio
@pytest.mark.parametrize('enforced', [True, False])
async def test_ordinary_submission_over_reference_limit_and_serialized_policy(tmp_path, enforced):
    runtime, p, client, brain = setup(tmp_path)
    c = brain.context_controller
    c.settings.update(enforce_budget=enforced, hard_limit=100)
    if enforced:
        with pytest.raises(TeacherFatal, match='capacity'):
            await brain._call(p)
        assert brain.calls == 0 and not client.bodies
    else:
        await brain._call(p)
        assert brain.calls == 1 and len(client.bodies) == 1
    result = estimate(c, brain, brain.conversation.items, seed=True)
    assert result['hard_limit_enforced'] is enforced
    assert json.loads(json.dumps(result))['hard_limit_enforced'] is enforced
    assert result['estimated_input'] + result['reserve_tokens'] > result['hard_limit']
    capacities = c.stage_records.read(kind='capacity')
    assert capacities[-1]['payload']['hard_limit_enforced'] is enforced


@pytest.mark.asyncio
async def test_over_limit_reset_seed_both_prepare_gates_and_confirmation_still_work(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    c.settings.update(enforce_budget=False, hard_limit=100)
    result = await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    assert result['control_handled'] and c.generation == 1
    assert client.reset_context.call_count == 1
    prepared = c.stage_records.read(kind='reset_prepared')[-1]['payload']['capacity']
    assert prepared['hard_limit_enforced'] is False and prepared['estimated_input'] > 100
    await brain._call(p)
    assert c.thread_id == 'new' and c.awaiting_delivery is False
    assert c.stage_records.read(kind='reset_confirmed')


@pytest.mark.asyncio
async def test_soft_84000_notice_survives_optout_and_can_reset(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c = brain.context_controller
    c.settings.update(reset_settings(config(enforce_budget=False)))
    # A real retained epoch over S (and H); only the first live call has this history.
    brain.conversation.add_error('ordinary historical text ' * 50000)
    c, cid = await ready(brain, p)
    notice = c.stage_records.read(kind='notice_prepared')[-1]['payload']
    assert notice['estimated_input'] >= 84000 and notice['soft_limit'] == 84000
    assert notice['hard_limit'] == 120000 and notice['hard_limit_enforced'] is False
    assert c.stage_notice['delivered']
    result = await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    assert result['control_handled'] and client.reset_context.call_count == 1


@pytest.mark.asyncio
async def test_optout_does_not_bypass_seed_identity_or_provider_failure(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    c.settings['enforce_budget'] = False
    with pytest.raises(ValueError, match='epoch/request'):
        await c.dispatch_actions(brain, control(p, epoch=999), p, cid, {'count': 0}, 4)
    client.reset_context.assert_not_called()
    def fail(body):
        raise RuntimeError('provider context limit refusal')
    client.create = fail
    with pytest.raises(RuntimeError, match='provider context limit refusal'):
        await brain._call(p)
    assert c.broken and c.stage_phase == 'unknown'


@pytest.mark.asyncio
@pytest.mark.parametrize('enforced', [True, False])
async def test_hash_receipt_seed_revalidation_respects_same_flag(tmp_path, monkeypatch, enforced):
    import oeh_policy.context.stage_reset as module
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    c.settings.update(enforce_budget=enforced, hard_limit=100)
    original = module.estimate
    estimates = []
    def controlled(*args, **kwargs):
        value = original(*args, **kwargs)
        estimates.append(value)
        if len(estimates) == 1:
            return {**value, 'estimated_input': 1, 'reserve_tokens': 0}
        return value
    monkeypatch.setattr(module, 'estimate', controlled)
    if enforced:
        with pytest.raises(ValueError, match='hash receipt exceeds capacity'):
            await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
        client.reset_context.assert_not_called()
    else:
        await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
        assert client.reset_context.call_count == 1
    assert len(estimates) == 2


@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
def test_optout_reaches_prestarted_first_and_reset_threads_only_when_selected(tmp_path, bounded, budget):
    from oeh_policy.codex_teacher import CodexClient
    from oeh_policy.teacher import TeacherBrain
    from oeh_policy.llm_contract import reset_contract, interaction_contract
    from test_task_tree_runtime import make_runtime
    runtime = make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher'].update(max_attempts=1, context_policy={
        'policy': 'reset-policy', 'input_limit': 50000, 'enforce_budget': False})
    client = CodexClient.__new__(CodexClient)
    client.prompt = 'warmup'; client.thread_id = None
    client.cfg = runtime.cfg['review']['teacher']; client.workdir = tmp_path
    requests = []
    def request(method, params, timeout):
        requests.append((method, params))
        return {'thread': {'id': str(len(requests)), 'path': 'fixture'}, 'model': 'fixture', 'reasoningEffort': 'low'}
    client.server = SimpleNamespace(request=request)
    TeacherBrain(runtime, client=client)
    client._open_thread(); client.reset_context(); client._open_thread()
    optout = reset_contract(staged=True, enforce_budget=False)
    assert all(optout in params['baseInstructions'] for _, params in requests)
    assert 'hard_limit_enforced=false' in optout
    assert 'Local staged-reset hard capacity refusal' not in reset_contract(staged=True)
    assert 'Local staged-reset hard capacity refusal' not in interaction_contract(task_tree=True)


@pytest.mark.asyncio
async def test_optout_does_not_bypass_source_revalidation(tmp_path, monkeypatch):
    from oeh_policy.context import reset_seed
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    c.settings.update(enforce_budget=False, hard_limit=100)
    original = reset_seed.build
    async def mismatched_snapshot(*args, **kwargs):
        staged, conversation, fetched, history, selection = await original(*args, **kwargs)
        # A prepared snapshot different from a fresh committed read must still fail.
        fetched['machine_state'] = {'different_source_version': True}
        return staged, conversation, fetched, history, selection
    monkeypatch.setattr(reset_seed, 'build', mismatched_snapshot)
    before = brain.conversation.body()
    with pytest.raises(ValueError, match='sources changed during preparation'):
        await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    client.reset_context.assert_not_called()
    assert c.generation == 0 and brain.conversation.body() == before
