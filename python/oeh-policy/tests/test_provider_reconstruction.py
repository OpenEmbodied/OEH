"""New-process reconstruction: real Context/transport plus explicit Kernel cases.

No provider, real account, GPU or simulator. Kernel tests use controlled numeric
perception and synthetic post-observations, and are marked separately.
"""
import asyncio
import copy
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from oeh_policy.codex_teacher import CodexClient
from oeh_policy.context import provider_reconstruction as recovery
from oeh_policy.teacher import TeacherUnavailable
from test_codex_turn_delivery import client as typed_client, terminal, BODY


@pytest.mark.parametrize('change', ['other', 'no_ack', 'no_terminal', 'no_thread', 'returned', 'retry', 'quota'])
def test_only_exact_matching_terminal_failure_is_eligible(change):
    c = typed_client([terminal()])
    with pytest.raises(TeacherUnavailable) as exc:
        c.create(BODY)
    value = exc.value
    e = value.errors[0]
    if change == 'other': e['code'] = 'other'
    if change == 'no_ack': e['turn_delivery']['start_acknowledged'] = False
    if change == 'no_terminal': e['turn_delivery']['matching_terminal'] = False
    if change == 'no_thread': e['turn_delivery']['terminal_thread_matches'] = False
    if change == 'returned': e['turn_delivery']['local_result_delivered'] = True
    if change == 'retry': e['retry'] = True
    if change == 'quota': e['code'] = 'usageLimitExceeded'
    with pytest.raises(recovery.Refused): recovery.delivery(value)


def test_exact_typed_failure_not_message_heuristic():
    c = typed_client([terminal()])
    with pytest.raises(TeacherUnavailable) as exc:
        c.create(BODY)
    assert recovery.delivery(exc.value)['terminal_error_code'] == 'responseStreamDisconnected'
    exc.value.args = ('Different diagnostic text cannot change eligibility',)
    assert recovery.delivery(exc.value)['matching_terminal']


def fake_client(cfg, tmp_path, monkeypatch, *, errors=1):
    state = tmp_path/'fake-rpc'
    state.mkdir()
    monkeypatch.setenv('FAKE_CODEX_STATE', str(state))
    monkeypatch.setenv('FAKE_CODEX_PLAN', json.dumps([{'error': 'responseStreamDisconnected'}]*errors+[{'mode': 'hold'}]))
    monkeypatch.setenv('FAKE_CODEX_MODELS', cfg['model'])
    monkeypatch.delenv('FAKE_CODEX_WIRE', raising=False)
    fake = Path(__file__).with_name('fake_reconstruction_app_server.py')
    return CodexClient(cfg, workdir=tmp_path, prompt='prestart fixture',
                       accounts=['/fixture/no-real-auth'], argv_prefix=[sys.executable, str(fake)]), state


def enabled_cfg(cfg):
    from oeh_policy.contracts import file_digest
    cfg['review']['provider_reconstruction'] = dict(enabled=True, max_rebuilds=1, cli_sha256=file_digest(Path(sys.executable)))
    cfg['review']['idle_wait'] = dict(protocol='oeh.planner-wait.v1', poll_seconds=.05)
    cfg['review']['teacher'].update(api='codex_app_server', model='fixture', max_attempts=1,
        codex_accounts_file='/fixture/not-used-with-explicit-test-account', request_timeout_s=None,
        context_policy={'policy': 'reset-policy', 'input_limit': 50000, 'soft_ratio': .6, 'enforce_budget': False})
    cfg['review']['teacher'].pop('prices_usd_per_million', None)
    return cfg


def assert_new_seed_definitions_are_self_contained(items):
    """Use the production expander on definitions collected only from NEW input."""
    from oeh_policy.context.retained_context import recent_interaction
    values = []
    for item in items:
        if item.get('type') == 'text':
            try: values.append(json.loads(item['text']))
            except ValueError: pass
    static, nodes, states = {}, {}, {}
    def collect(value):
        if isinstance(value, list):
            for v in value: collect(v)
        elif isinstance(value, dict):
            static.update(value.get('context_static_definitions', {}))
            nodes.update(value.get('semantic_node_definitions', {}))
            state = value.get('state_context', {})
            anchor = state.get('context_state_id')
            if anchor:
                for key, v in state.get('framework_context', {}).items():
                    if not isinstance(v, dict) or set(v) != {'context_state_ref'}:
                        states[anchor+'/framework_context/'+key] = v
                states[anchor+'/machine_state'] = state.get('machine_state')
            for v in value.values(): collect(v)
    collect(values)
    result = recent_interaction({'records': [dict(kind='public_input', payload=v) for v in values]}, static, nodes, states)
    def check(value):
        if isinstance(value, list):
            for v in value: check(v)
        elif isinstance(value, dict):
            assert set(value) not in ({'context_static_ref'}, {'context_state_ref'})
            assert 'semantic_node_ref' not in value
            for v in value.values(): check(v)
    check(result)


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='explicit actual Kernel required')
@pytest.mark.parametrize('case', ['recover_then_dispatch', 'second_failure_bounded', 'enforced_budget_refuses',
    'known_prefix_after_action', 'normal_later_calls', 'late_second_failure', 'malformed_new_answer',
    'unknown_history_refuses', 'cancel_new_preflight', 'cancel_before_rpc_assignment',
    'unconfirmed_reset_seed_failure'])
async def test_actual_kernel_new_process_context_and_native_receipt(tmp_path, config, observation, backend, monkeypatch, case):
    from types import SimpleNamespace
    from oeh_policy import stmem_runtime
    from oeh_policy.runtime import Runtime
    from oeh_policy.robodojo_clock import RoboDojoClock
    from oeh_policy.perception.stmem_perception import PerceptionWorker
    from oeh_policy.planner_wait import ready
    from test_multiview import FakeModels, capture
    from test_review_mode import review_config
    models, cap = FakeModels(), capture()
    cal = tmp_path/'camera.json'
    cal.write_text(json.dumps({'cam_head': {**cap['views'][0]['calibration'], 'source': 'observation'}}))
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    cfg.update(mode='planner', wall_seconds=120, semmem={'policy': 'hierarchical-policy'},
        stmem={**models.cfg, **{k: '/fixture' for k in ('python', 'da3_checkpoint', 'sam3_checkpoint')},
            'calibration_file': str(cal), 'camera': 'cam_head', 'labels': ['charger'], 'perception_seconds': .5})
    enabled_cfg(cfg)
    if case == 'enforced_budget_refuses':
        cfg['review']['llm_token_budget'] = {'limit': 7000000, 'reference_steps': 700}
        cfg['review']['teacher']['request_timeout_s'] = 30
    original = stmem_runtime.SpatialWorkerClient
    class Spatial(original):
        async def start(self): self.worker = PerceptionWorker({**models.cfg, 'labels': ['charger']}, self.directory/'perception', models)
        async def request(self, payload, timeout): return self.worker.process(payload)
        async def read_snapshot(self):
            value = await super().read_snapshot(); value['perception'] = 'available'; return value
    monkeypatch.setattr(stmem_runtime, 'SpatialWorkerClient', Spatial)
    client, state = fake_client(cfg['review']['teacher'], tmp_path, monkeypatch, errors=2 if case == 'second_failure_bounded' else 1)
    if case == 'unconfirmed_reset_seed_failure':
        cfg['review']['teacher']['context_policy']['soft_ratio'] = .01
        monkeypatch.setenv('FAKE_CODEX_PLAN', json.dumps([{'mode':'eef','after_query':True},
            {'mode':'reset', 'epoch':0, 'execution_history_start_time_s':0.},
            {'error':'responseStreamDisconnected'}, {'mode':'hold'}]))
    if case == 'known_prefix_after_action':
        monkeypatch.setenv('FAKE_CODEX_PLAN', json.dumps([{'mode':'eef','after_query':True}, {'error':'responseStreamDisconnected'}, {'mode':'hold'}]))
    if case == 'late_second_failure':
        monkeypatch.setenv('FAKE_CODEX_PLAN', json.dumps([{'error':'responseStreamDisconnected'}, {'mode':'hold'}, {'error':'responseStreamDisconnected'}]))
    if case == 'malformed_new_answer':
        monkeypatch.setenv('FAKE_CODEX_PLAN', json.dumps([{'error':'responseStreamDisconnected'}, {'text':'{}'}]))
    new_preflight = threading.Event()
    popen_entered, release_popen = threading.Event(), threading.Event()
    fresh_processes = []
    fresh_clients = []
    if case in ('cancel_new_preflight', 'cancel_before_rpc_assignment'):
        original_preflight = CodexClient.preflight
        calls = []
        def blocked_preflight(value):
            calls.append(value)
            if len(calls) > 1:
                fresh_clients.append(value)
            result = original_preflight(value)
            if len(calls) > 1 and case == 'cancel_new_preflight':
                fresh_processes.append(value.server.process)
                new_preflight.set()
                value.closed.wait(10)
            return result
        monkeypatch.setattr(CodexClient, 'preflight', blocked_preflight)
        if case == 'cancel_before_rpc_assignment':
            from oeh_policy import codex_teacher
            original_popen = codex_teacher.subprocess.Popen
            peer_launches = []
            def controlled_popen(argv, *args, **kwargs):
                if any(str(v).endswith('fake_reconstruction_app_server.py') for v in argv):
                    peer_launches.append(list(argv))
                    if len(peer_launches) == 2:
                        # Rpc already opened stderr, but Popen has not returned
                        # and CodexClient.server is still None.
                        popen_entered.set()
                        assert release_popen.wait(10), 'test must release its controlled Popen barrier'
                        process = original_popen(argv, *args, **kwargs)
                        fresh_processes.append(process)
                        return process
                return original_popen(argv, *args, **kwargs)
            monkeypatch.setattr(codex_teacher.subprocess, 'Popen', controlled_popen)
    runtime = Runtime(cfg, backend, teacher_model=client)
    sim = SimpleNamespace(_sim_step_counter=0, physics_dt=.04)
    clock = RoboDojoClock(SimpleNamespace(sim=sim))
    observation['vision'] = {v['camera']: {'color': v['rgb'], 'stmem_calibration': v['calibration']} for v in cap['views']}
    try:
        await runtime.start()
        model = SimpleNamespace(cfg=runtime.cfg, runtime=runtime, loop=asyncio.get_running_loop())
        ready(model, {'protocol': 'oeh.planner-wait.v1', 'episode_id': runtime.episode_id,
                      'configuration_sha256': runtime.identity['configuration_sha256']})
        observation['simulation_clock'] = clock.sample()
        await runtime.update_obs(observation)
        if case == 'unknown_history_refuses':
            runtime.memory.action_history.record('admitted', request_id='unknown-previous', exec_id='unresolved')
        async def acknowledge(actions):
            for row in actions:
                ticket = await runtime.before_action(row)
                observation['state'].update(copy.deepcopy(row)); sim._sim_step_counter += 1
                await runtime.after_action(ticket, row, observation['state'], False, simulation_clock=clock.sample())
                for view in observation['vision'].values(): view['stmem_calibration']['capture_sequence'] += 1
                observation['simulation_clock'] = clock.sample()
                await runtime.update_obs(observation)
            for _ in range(100):
                if runtime.executing is None: break
                await asyncio.sleep(.01)
        prefix = 0
        if case in ('known_prefix_after_action', 'unconfirmed_reset_seed_failure'):
            first = await asyncio.wait_for(runtime.get_action(), 40)
            await acknowledge(first)
            assert runtime.gate.step == 1
            prefix = 1
        if case in ('cancel_new_preflight', 'cancel_before_rpc_assignment'):
            pending = asyncio.create_task(runtime.get_action())
            event = popen_entered if case == 'cancel_before_rpc_assignment' else new_preflight
            assert await asyncio.to_thread(event.wait, 10)
            if case == 'cancel_before_rpc_assignment':
                assert fresh_clients and fresh_clients[-1].server is None
                closing = asyncio.create_task(runtime.close('cancel_before_new_rpc_pointer_assignment'))
                for _ in range(100):
                    if fresh_clients[-1].closed.is_set(): break
                    await asyncio.sleep(.01)
                assert fresh_clients[-1].closed.is_set()
                assert fresh_clients[-1].server is None
                release_popen.set()
                await asyncio.wait_for(closing, 30)
            else:
                await runtime.close('explicit_cancel_during_new_transport_preflight')
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            for _ in range(100):
                if all(p.poll() is not None for p in fresh_processes): break
                await asyncio.sleep(.01)
            assert fresh_processes and all(p.poll() is not None for p in fresh_processes)
            for _ in range(100):
                sealed = runtime.teacher.context_controller.stage_records.read(kind='provider_reconstruction_cleanup_sealed')
                if sealed: break
                await asyncio.sleep(.01)
            assert sealed and sealed[-1]['payload']['preflight_worker_terminal'] is True
            assert sealed[-1]['payload']['final_close_complete'] is True
            assert runtime.gate.step == 0
            return
        if case in ('second_failure_bounded', 'enforced_budget_refuses', 'malformed_new_answer', 'unknown_history_refuses'):
            with pytest.raises(Exception): await asyncio.wait_for(runtime.get_action(), 40)
            reserved = runtime.teacher.context_controller.stage_records.read(kind='provider_reconstruction_reserved')
            assert len(reserved) == (0 if case in ('enforced_budget_refuses', 'unknown_history_refuses') else 1)
            assert runtime.gate.step == 0
            assert not any(r['kind'] == 'native_action_authorized' for r in runtime.events)
            return
        rows = await asyncio.wait_for(runtime.get_action(), 40)
        assert len(rows) == 1
        brain = runtime.teacher
        controller = brain.context_controller
        journal = controller.stage_records.read()
        assert len([r for r in journal if r['kind'] == 'provider_reconstruction_reserved']) == 1
        assert len([r for r in journal if r['kind'] == 'provider_reconstruction_confirmed']) == 1
        reset_prefix = int(case == 'unconfirmed_reset_seed_failure')
        assert brain.calls == 2+prefix+reset_prefix and brain.failed_calls == 1
        assert controller.generation == 1+reset_prefix and not controller.broken and not runtime.context_recovery_pending
        assert brain.client is not client and client.closed.is_set()
        assert client.server is None
        assert brain.client.thread_id != next(r['payload']['turn_delivery']['thread_id'] for r in journal if r['kind'] == 'provider_reconstruction_reserved')
        reserved = next(r['payload'] for r in journal if r['kind'] == 'provider_reconstruction_reserved')
        assert reserved['unknown_provider_usage'] is True and reserved['rebuild_count'] == 1
        assert reserved['known_usage_lower_bound']['input_tokens'] == 17
        assert reserved['known_usage_lower_bound']['output_tokens'] == 3
        assert any(r['kind'] == 'delivery_unknown' for r in journal)
        assert sum(r['kind'] == 'model_failure' for r in runtime.events) == 1
        assert not any(r['kind'] in ('teacher_failed', 'teacher_fatal') for r in runtime.events)
        assert runtime.gate.step == prefix and backend.calls == prefix
        if prefix:
            assert runtime.planner_candidate is not None and runtime.planner_candidate['stamp'][0] == 1
            assert sum(r['kind'] == 'planner_after_action_consumed' for r in runtime.events) == 1
        await acknowledge(rows)
        assert runtime.gate.step == 1+prefix
        assert len([r for r in runtime.events if r['kind'] == 'oeh_receipt']) == 1+prefix
        assert len([r for r in runtime.events if r['kind'] == 'action_executed']) == 1+prefix
        requests = [json.loads(s) for s in (state/'requests.jsonl').read_text().splitlines()]
        starts = [r for r in requests if r['method'] == 'turn/start']
        failed_index = prefix+reset_prefix
        assert len(starts) == 2+prefix+reset_prefix and starts[failed_index]['params']['threadId'] != starts[failed_index+1]['params']['threadId']
        assert starts[failed_index]['params']['input'] != starts[failed_index+1]['params']['input']
        new_input = starts[failed_index+1]['params']['input']
        if reset_prefix:
            kinds = [r['kind'] for r in journal]
            assert kinds.count('reset_requested') == 1 and kinds.count('reset_prepared') == 1
            assert kinds.index('reset_prepared') < kinds.index('delivery_unknown') < kinds.index('provider_reconstruction_reserved')
            assert reserved['checkpoint']['context_epoch'] == 1
            assert controller.old_thread == starts[failed_index]['params']['threadId']
            assert controller.stage_context_retention['execution_evidence']['requested_start_time_s'] == 0.
            assert controller.stage_seed is None and not controller.awaiting_delivery
            assert any('context_reset_receipt' in x.get('text','') for x in starts[failed_index]['params']['input'])
        assert_new_seed_definitions_are_self_contained(new_input)
        assert any('provider_stream_reconstruction' in x.get('text', '') for x in new_input)
        if prefix and not reset_prefix:
            assert any('wam_query_response' in x.get('text', '') for x in new_input)
        if reset_prefix:
            # The explicit LLM reset already retired the delivered raw query
            # reply. The valid candidate and consumed-query event, checked
            # above, survive; host reconstruction must not re-query it.
            assert sum(r['kind'] == 'planner_after_action_consumed' for r in runtime.events) == 1
        assert controller._provider_reconstruction is None
        if case == 'normal_later_calls':
            later = await asyncio.wait_for(runtime.get_action(), 40)
            await acknowledge(later)
            assert brain.calls == 3 and controller._provider_reconstruction is None
            assert len(controller.stage_records.read(kind='provider_reconstruction_reserved')) == 1
        if case == 'late_second_failure':
            with pytest.raises(Exception): await asyncio.wait_for(runtime.get_action(), 40)
            assert len(controller.stage_records.read(kind='provider_reconstruction_reserved')) == 1
            assert runtime.gate.step == 1 and brain.failed_calls == 2
    finally:
        release_popen.set()  # A failed test must not strand its own CPU worker.
        await runtime.close('controlled_reconstruction_cpu_test_end')


def test_absent_false_flags_do_not_change_config_or_model_contract():
    cfg = {'mode': 'planner', 'review': {}}
    before = copy.deepcopy(cfg)
    recovery.validate_config(cfg)
    assert cfg == before and not recovery.enabled(cfg)
    cfg['review']['provider_reconstruction'] = False
    recovery.validate_config(cfg)
    assert cfg['review']['provider_reconstruction'] is False and not recovery.enabled(cfg)
    cfg['review']['provider_reconstruction'] = {'enabled': False, 'max_rebuilds': 1, 'cli_sha256': '0'*64}
    assert not recovery.enabled(cfg)
    recovery.validate_config(cfg)


def test_max_rebuild_count_cannot_be_increased_silently():
    cfg = {'review': {'provider_reconstruction': {'enabled': False, 'max_rebuilds': 2, 'cli_sha256': '0'*64}}}
    with pytest.raises(ValueError): recovery.validate_config(cfg)


@pytest.mark.parametrize('condition', ['native_cap', 'cap_mismatch', 'expired_deadline'])
def test_existing_cap_and_gateway_monotonic_deadline_refuse_before_any_new_call(condition):
    from oeh_policy.gateway import ExecutionGate
    gate = ExecutionGate(lambda *a: None, native_step_limit=3, deadline=None)
    if condition == 'native_cap': gate.step = 3
    if condition == 'expired_deadline': gate.deadline = time.monotonic()-1
    runtime = SimpleNamespace(gate=gate, cfg={'native_step_limit': 2 if condition == 'cap_mismatch' else 3})
    with pytest.raises(recovery.Refused, match='cap or execution deadline'):
        recovery.raw_boundary(runtime, {'request_id': 'r'})


@pytest.mark.asyncio
async def test_confirmed_explicit_earlier_execution_window_survives_host_rebuild_selection(tmp_path):
    from test_stage_reset_policy import setup, ready, control
    runtime, packet, client, brain = setup(tmp_path)
    controller, call_id = await ready(brain, packet)
    envelope = control(packet)
    envelope['action']['execution_history_start_time_s'] = 0.
    await controller.dispatch_actions(brain, envelope, packet, call_id, {'count':0}, 4)
    await brain._call(packet)
    assert controller.stage_context_retention['execution_evidence']['requested_start_time_s'] == 0.
    assert await recovery.inherited_execution_start(controller) == 0.


@pytest.mark.asyncio
async def test_v5_single_close_race_reproduced_then_explicitly_cleaned(tmp_path, monkeypatch, record_property):
    """Actual Rpc/Popen, zero provider turns: reproduce v5 without leaving a child."""
    from oeh_policy import codex_teacher
    cfg = dict(api='codex_app_server', model='fixture', reasoning_effort='low',
        max_attempts=1, request_timeout_s=None, codex_accounts_file='/fixture/unused')
    client, _ = fake_client(cfg, tmp_path, monkeypatch)
    original = codex_teacher.subprocess.Popen
    entered, release, worker_done = threading.Event(), threading.Event(), threading.Event()
    def controlled(argv, *args, **kwargs):
        if any(str(v).endswith('fake_reconstruction_app_server.py') for v in argv):
            assert (client.local/'app-server-1.stderr').is_file()
            assert client.server is None
            entered.set()
            assert release.wait(10)
        return original(argv, *args, **kwargs)
    monkeypatch.setattr(codex_teacher.subprocess, 'Popen', controlled)
    def worker():
        try: return client.preflight()
        finally: worker_done.set()
    pending = asyncio.create_task(asyncio.to_thread(worker))
    late = None
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError): await pending
        await asyncio.to_thread(client.close)  # Exact v5 one-close behavior.
        assert client.closed.is_set() and client.server is None
        record_property('v5_close_returned_with_server_none', True)
        release.set()
        assert await asyncio.to_thread(worker_done.wait, 10)
        late = client.server.process
        assert late.poll() is None
        record_property('late_child_spawn_after_v5_close_reproduced', True)
    finally:
        release.set()
        await asyncio.to_thread(worker_done.wait, 10)
        await asyncio.to_thread(client.close)
        if late is not None:
            assert late.poll() is not None
        record_property('reproducer_final_actor_cleanup_confirmed', True)
