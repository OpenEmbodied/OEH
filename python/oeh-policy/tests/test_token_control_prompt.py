"""The selected protocol reaches real thread/start, including prestarted clients."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oeh_policy import codex_teacher
from oeh_policy.teacher import runtime_prompt
from test_codex_teacher import fake, first_body, codex_program, requests, teacher_cfg


@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('staged', [False, True])
@pytest.mark.parametrize('prestarted', [False, True])
@pytest.mark.parametrize('mode', ['review-stmem', 'planner', 'planner-active'])
def test_null_protocol_is_sent_once_per_fresh_thread(fake, tmp_path, bounded, staged, prestarted, mode):
    state, _ = fake
    cfg = json.loads((Path(__file__).parents[1]/'examples/openwam-review-stmem.template.json').read_text())
    cfg['mode'] = 'planner' if mode == 'planner-active' else mode
    if mode == 'planner-active': cfg['active_view'] = {'execution':'bounded_eef'}
    cfg['review'].pop('llm_token_budget', None)
    teacher = cfg['review']['teacher']
    teacher.update(api='codex_app_server', channel='python', request_timeout_s=None, max_attempts=1)
    teacher['input_context'] = {'enforce_budget': bounded}
    teacher['context_policy'] = ({'policy':'reset-policy','input_limit':120000,'reserve_tokens':12000}
                                 if staged else 'base-policy')
    runtime = SimpleNamespace(cfg=cfg, contract=SimpleNamespace(benchmark='robodojo'))
    prompt = runtime_prompt(runtime)
    assert ('Active observation (opt-in bounded EEF' in prompt) == (mode == 'planner-active')
    line = 'Model turns have no wall-clock deadline'
    assert prompt.count(line) == 1
    assert prompt.count('response_timing is an advisory wall-time snapshot') == 1
    assert prompt.count('Return compact JSON:') == 1
    assert 'Never omit required edit/target/assessment placeholders' in prompt
    assert 'query that can resolve it' in prompt
    assert ('A query\'s subgoal is requested intent' in prompt) == (mode != 'review-stmem')
    assert ('not silently replace an unresolved parent achievement condition' in prompt) == (mode != 'review-stmem')
    assert 'Prefer a suitable WAM prefix' not in prompt
    teacher['request_timeout_s'] = 150
    assert line not in runtime_prompt(runtime)
    teacher['request_timeout_s'] = None
    wirecfg = teacher_cfg(**codex_program(tmp_path), request_timeout_s=None, max_attempts=1)
    if prestarted:
        future = codex_teacher.prestart(wirecfg, prompt)
        client, _ = future.result(timeout=10)
    else:
        client = codex_teacher.CodexClient(wirecfg, workdir=tmp_path, prompt=prompt)
    try:
        for epoch in range(2):
            if epoch:
                client.reset_context()
            conversation = codex_teacher.CodexConversation(wirecfg, 'ep', prompt)
            result, _ = client.create(first_body(conversation))
            assert result['status'] == 'completed'
        starts = [r for r in requests(state) if r['method'] == 'thread/start']
        assert len(starts) == 2
        assert all(r['params']['baseInstructions'] == prompt for r in starts)
        assert all(r['params']['baseInstructions'].count(line) == 1 for r in starts)
        assert all(r['params']['baseInstructions'].count('When multiview perception is enabled') == 1 for r in starts)
        assert all(r['params']['baseInstructions'].count('Return compact JSON:') == 1 for r in starts)
        assert all(r['params']['baseInstructions'].count('response_timing is an advisory wall-time snapshot') == 1 for r in starts)
    finally:
        client.close()


@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('prestarted', [False, True])
@pytest.mark.parametrize('mode', ['review-stmem', 'planner', 'planner-active'])
def test_finite_budget_compact_contract_reaches_first_and_reset_thread(fake, tmp_path, bounded, prestarted, mode):
    state, _ = fake
    cfg = json.loads((Path(__file__).parents[1]/'examples/openwam-review-stmem.template.json').read_text())
    cfg['mode'] = 'planner' if mode == 'planner-active' else mode
    if mode == 'planner-active': cfg['active_view'] = {'execution':'bounded_eef'}
    cfg['review']['llm_token_budget'] = {'limit': 7000000}
    teacher = cfg['review']['teacher']
    teacher.update(api='codex_app_server', channel='python', request_timeout_s=150, max_attempts=1)
    teacher['input_context'] = {'enforce_budget': bounded}
    teacher['context_policy'] = {'policy': 'reset-policy', 'input_limit': 120000, 'reserve_tokens': 12000}
    runtime = SimpleNamespace(cfg=cfg, contract=SimpleNamespace(benchmark='robodojo'))
    prompt = runtime_prompt(runtime)
    assert ('Active observation (opt-in bounded EEF' in prompt) == (mode == 'planner-active')
    assert 'Model turns have no wall-clock deadline' not in prompt
    assert prompt.count('Return compact JSON:') == 1
    assert ('Uncertainty alone still does not authorize edit/eef takeover' in prompt) == (mode == 'review-stmem')
    assert 'Histor' in prompt and 'returned query evidence' in prompt
    assert ('A query\'s subgoal is requested intent' in prompt) == (mode != 'review-stmem')
    assert ('not silently replace an unresolved parent achievement condition' in prompt) == (mode != 'review-stmem')
    assert 'Prefer a suitable WAM prefix' not in prompt
    wirecfg = teacher_cfg(**codex_program(tmp_path), request_timeout_s=150, max_attempts=1)
    client = codex_teacher.prestart(wirecfg, prompt).result(timeout=10)[0] if prestarted else (
        codex_teacher.CodexClient(wirecfg, workdir=tmp_path, prompt=prompt))
    try:
        for epoch in range(2):
            if epoch:
                client.reset_context()
            conversation = codex_teacher.CodexConversation(wirecfg, 'ep', prompt)
            assert client.create(first_body(conversation))[0]['status'] == 'completed'
        starts = [r for r in requests(state) if r['method'] == 'thread/start']
        assert len(starts) == 2
        assert all(r['params']['baseInstructions'] == prompt for r in starts)
        assert all(r['params']['baseInstructions'].count('When multiview perception is enabled') == 1 for r in starts)
    finally:
        client.close()
