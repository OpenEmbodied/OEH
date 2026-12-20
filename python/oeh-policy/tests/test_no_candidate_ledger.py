"""Reset retains its chosen evidence once, without an added episode-wide ledger."""
import json

import pytest

from oeh_policy.context.reset_capacity import validate_policy
from test_stage_reset_policy import setup, ready, control


def occurrences(value, key):
    if isinstance(value, dict):
        return int(key in value) + sum(occurrences(v, key) for v in value.values())
    if isinstance(value, list):
        return sum(occurrences(v, key) for v in value)
    return 0


@pytest.mark.parametrize('old_value', ['off', 'evidence-v1', True, None, 'latest-only'])
def test_retired_setting_is_explicitly_rejected(old_value):
    with pytest.raises(ValueError, match='candidate_retirement was removed'):
        validate_policy({'policy': 'reset-policy', 'input_limit': 120000,
                         'candidate_retirement': old_value}, {})
    assert 'candidate_retirement' not in validate_policy({'policy': 'reset-policy', 'input_limit': 120000}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
async def test_actual_reset_contains_one_current_proposal_and_existing_recovery_evidence(tmp_path, bounded, budget):
    runtime, packet, client, brain = setup(tmp_path, bounded=bounded, budget=budget)
    controller, call_id = await ready(brain, packet)
    await controller.dispatch_actions(brain, control(packet), packet, call_id, {'count': 0}, 4)
    packets = []
    for item in brain.conversation.items:
        if item.get('type') != 'text':
            continue
        try: packets.append(json.loads(item['text']))
        except ValueError: pass
    assert occurrences(packets, 'student_proposal') == 1
    assert occurrences(packets, 'candidate_decision_history') == 0
    assert occurrences(packets, 'execution_evidence') == 2  # receipts plus coverage metadata, no second receipt store
    assert occurrences(packets, 'historical_interaction') == 1
    assert occurrences(packets, 'semantic_node_definitions') > 0
    prepared = controller.stage_records.read(kind='reset_prepared')[-1]['payload']
    assert 'candidate_retirement' not in prepared['selection']
    assert 'candidate_decision_history' not in brain.prompt
    assert 'semantic_node_definitions' in brain.prompt
    await brain._call(packet)
    assert not controller.awaiting_delivery and not runtime.context_recovery_pending


@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
def test_actual_prestarted_thread_and_rotation_keep_only_supported_protocol(tmp_path, bounded, budget):
    from types import SimpleNamespace
    from oeh_policy.codex_teacher import CodexClient
    from oeh_policy.teacher import TeacherBrain
    from test_task_tree_runtime import make_runtime
    runtime = make_runtime(tmp_path, api='codex_app_server', bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher'].update(max_attempts=1, context_policy={'policy': 'reset-policy', 'input_limit': 50000})
    client = CodexClient.__new__(CodexClient)
    client.prompt = 'stale prestart'; client.thread_id = None
    client.cfg = runtime.cfg['review']['teacher']; client.workdir = tmp_path
    requests = []
    def request(method, params, timeout):
        requests.append((method, params))
        return {'thread': {'id': str(len(requests)), 'path': 'fixture'}, 'model': 'fixture', 'reasoningEffort': 'low'}
    client.server = SimpleNamespace(request=request)
    brain = TeacherBrain(runtime, client=client)
    client._open_thread(); client.reset_context(); client._open_thread()
    for _, params in requests:
        actual = params['baseInstructions']
        assert actual == brain.prompt
        assert 'candidate_decision_history' not in actual and 'candidate_retirement' not in actual
        assert 'semantic_node_definitions' in actual and 'execution_history_start_time_s' in actual
        assert 'stale prestart' not in actual
