"""LLM-first ownership, optional WAM, native freshness and shared Memory contracts."""
import asyncio
import copy
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from jsonschema import validate

from oeh_policy import planner
from oeh_policy.contracts import project_observation, validate_config
from oeh_policy.review import ReviewMethod, validate_teacher_response
from oeh_policy.runtime import Runtime, RoboDojoContract, ReviewState, MotionPlugin
from oeh_policy.teacher import TeacherBrain, runtime_prompt, runtime_tool
from oeh_policy.context.action_executor import dispatch
from test_task_tree_runtime import make_runtime, RecordingClient, mutation
from test_task_tree import prepare
from test_review_mode import assessment, empty_fields, review_config


def setup(tmp_path, config, observation, backend, *, tree=False):
    runtime = make_runtime(tmp_path)
    runtime.cfg.update(config, mode='planner', max_chunk_steps=2)
    runtime.cfg['review'] = {'call_seconds': 3, 'hold_reserve_s': 1,
        'teacher': {'api': 'openai_responses', 'model': 'fixture', 'reasoning_effort': 'low', 'max_invalid': 4}}
    if not tree:
        runtime.cfg.pop('semmem', None)
    runtime.cfg['stmem'] = {'max_query_calls': 4}
    runtime.method = ReviewMethod(runtime.cfg)
    runtime.contract = RoboDojoContract()
    runtime.observation = project_observation(observation)
    runtime.method.seed(runtime.observation['state'])
    runtime.backend = backend
    runtime.gate = SimpleNamespace(step=0, stopped=False, stop=Mock())
    runtime.review = ReviewState()
    runtime.planner_observation_sequence = 1
    runtime.guard = None
    runtime._record_action_memory = Mock()
    planner.begin_observation(runtime)
    packet = {'request_id': 'r', 'decision': 0, 'sim_time_s': 0., 'task_started': False,
        'native_step': 0, 'remaining_steps': 50, 'instruction': runtime.observation['instruction'],
        'candidate_id': runtime.review.candidate_id, 'observation_id': runtime.review.observation_id,
        'planner': {'owner': 'primary_llm', 'wam_status': 'not_queried'},
        **runtime.method.packet_state([], runtime.observation['state'])}
    runtime.review.packet = packet
    runtime.memory.observe(packet, runtime.observation)
    return runtime, packet


def query(packet, ident='q', subgoal='approach the charger'):
    return {'kind': 'query_wam', 'request_id': packet['request_id'], 'query_id': ident,
            'subgoal': subgoal, 'reason': 'Compare the learned proposal with the planned approach.'}


def action(packet, mode='eef', candidate=None):
    return {'request_id': packet['request_id'], 'mode': mode, 'steps': 1,
        'reason': 'Execute the selected bounded action.', 'candidate_id': candidate,
        'assessment': assessment(first=not packet['task_started'], intent='uncertain'),
        'edit': None, 'target': empty_fields(packet)['target'] if mode == 'eef' else None}


def envelope(action, binding=None, update=None):
    return {'action': action, 'memory_update': None, 'memory_query': [], 'stmem_working_set': None,
            'semmem_update': update, 'task_binding': binding, 'after_action': []}


@pytest.mark.asyncio
async def test_first_packet_wakes_llm_without_wam(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime._review_candidate = AsyncMock(side_effect=AssertionError('automatic WAM'))
    runtime._review_wake = AsyncMock()
    await Runtime._review_packet(runtime)
    runtime._review_wake.assert_awaited_once()
    assert backend.calls == 0 and backend.updates == []
    assert runtime.review.candidate == []


@pytest.mark.asyncio
async def test_native_observation_does_not_update_wam_until_query(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime.stmem = None  # This test isolates the public backend boundary.
    runtime._student_subgoal_input = lambda value: Runtime._student_subgoal_input(runtime, value)
    runtime.client = SimpleNamespace(call=AsyncMock())
    await Runtime.update_obs(runtime, observation)
    assert backend.updates == [] and backend.calls == 0
    assert runtime.planner_observation_sequence == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('unavailable_worker',[False,True])
async def test_scale_rejection_keeps_planner_alive_but_worker_failure_still_stops(
        tmp_path,config,observation,backend,unavailable_worker):
    runtime,_=setup(tmp_path,config,observation,backend)
    runtime.cfg['stmem']['camera']='cam_head'
    spatial={'entities':[],'perception':{'status':'geometry_unavailable','fresh_geometry':False}}
    if unavailable_worker:spatial['status']='stale_worker_unavailable'
    runtime.stmem=SimpleNamespace(calibration={'cam_head':{'source':'fixture'}},observe=AsyncMock(return_value=spatial))
    runtime.update_simulation_clock=AsyncMock()
    runtime._packet_sim_time=lambda:0.
    runtime._student_subgoal_input=lambda value:Runtime._student_subgoal_input(runtime,value)
    runtime.client=SimpleNamespace(call=AsyncMock())
    if unavailable_worker:
        with pytest.raises(RuntimeError,match='per-frame spatial perception unavailable'):
            await Runtime.update_obs(runtime,observation)
        runtime.gate.stop.assert_called_once_with('per_frame_perception_unavailable')
    else:
        await Runtime.update_obs(runtime,observation)
        runtime.gate.stop.assert_not_called()
        assert runtime.latest_spatial_context['perception']['fresh_geometry'] is False
        assert runtime.planner_observation_sequence==2
    assert backend.calls==0 and backend.updates==[]


@pytest.mark.parametrize('mode', ['eef', 'home', 'hold'])
def test_direct_planning_needs_no_failed_assessment(tmp_path, config, observation, backend, mode):
    runtime, packet = setup(tmp_path, config, observation, backend)
    response = action(packet, mode)
    planner.check_decision(runtime, response, None)
    decision = validate_teacher_response(response, packet, runtime.method.limits, planner=True)
    assert decision['mode'] == mode and decision['trigger'] == 'planner_choice'
    if mode != 'hold':
        with pytest.raises(ValueError, match='takeover requires'):
            validate_teacher_response(response, packet, runtime.method.limits)


@pytest.mark.asyncio
async def test_query_is_read_only_idempotent_and_uses_explicit_subgoal(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    original = copy.deepcopy(runtime.observation)
    result = await planner.query_wam(runtime, query(packet), packet, None)
    assert result['status'] == 'proposed' and result['executed_steps'] == 0
    assert backend.calls == 1 and runtime.gate.step == 0
    assert backend.updates[-1]['instruction'] == original['instruction'] + '\ncurrent subgoal: approach the charger'
    assert 'native_success' not in backend.updates[-1]
    assert runtime.observation['instruction'] == original['instruction']
    assert packet['student_proposal']['rows'] == 2
    assert 'student_proposal' not in result  # Table only once in the model's state packet.
    planner.check_candidate(runtime, result['candidate_id'], None)
    assert await planner.query_wam(runtime, query(packet), packet, None) == result
    assert backend.calls == 1
    with pytest.raises(ValueError, match='different inputs'):
        await planner.query_wam(runtime, query(packet, subgoal='different'), packet, None)


@pytest.mark.asyncio
async def test_replacement_and_native_hold_retire_candidates(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    first = await planner.query_wam(runtime, query(packet), packet, None)
    second = await planner.query_wam(runtime, query(packet, 'q2'), packet, None)
    with pytest.raises(ValueError, match='exact current'):
        planner.check_candidate(runtime, first['candidate_id'], None)
    assert (await planner.query_wam(runtime, query(packet), packet, None))['status'] == 'retired'
    runtime.gate.step += 1
    with pytest.raises(ValueError, match='expired'):
        planner.check_candidate(runtime, second['candidate_id'], None)
    assert (await planner.query_wam(runtime, query(packet, 'q3'), packet, None))['status'] == 'stale'
    assert backend.calls == 2


@pytest.mark.asyncio
async def test_observation_change_during_inference_never_installs_candidate(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    started, release = threading.Event(), threading.Event()
    original = backend.get_action
    def blocked():
        started.set(); release.wait(2)
        return original()
    backend.get_action = blocked
    pending = asyncio.create_task(planner.query_wam(runtime, query(packet), packet, None))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        runtime.planner_observation_sequence += 1
    finally:
        release.set()
    assert (await pending)['status'] == 'stale'
    assert runtime.planner_candidate is None and runtime.review.candidate == []


@pytest.mark.asyncio
async def test_failed_query_allows_direct_eef_and_never_falls_back(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    backend.get_action = Mock(side_effect=RuntimeError('synthetic unavailable'))
    result = await planner.query_wam(runtime, query(packet), packet, None)
    assert result['status'] == 'failed'
    assert runtime.planner_candidate is None
    runtime.gate.stop.assert_not_called()
    planner.check_decision(runtime, action(packet), None)
    with pytest.raises(RuntimeError, match='no automatic WAM fallback'):
        await Runtime._review_harness(runtime, 'fallback', 'teacher failed')


@pytest.mark.parametrize('tree', [False, True])
def test_prompt_schema_no_review_takeover_and_shared_memory(tmp_path, config, observation, backend, tree):
    runtime, packet = setup(tmp_path, config, observation, backend, tree=tree)
    prompt = runtime_prompt(runtime)
    assert 'primary LLM owns' in prompt and 'no second student model' in prompt
    assert 'Unchanged baseline gate prompt' not in prompt
    assert 'STMem stores spatial evidence' in prompt
    assert ('first unfinished smallest subgoal' in prompt) == tree
    tool = runtime_tool(runtime)
    fields = envelope(query(packet))
    if not tree:
        fields.pop('semmem_update'); fields.pop('task_binding')
    validate(fields, tool['parameters'])
    fields['action'] = action(packet)
    validate(fields, tool['parameters'])
    fields['action'] = action(packet, 'wam', 'c')
    validate(fields, tool['parameters'])
    with pytest.raises(ValueError, match='exact current'):
        planner.check_decision(runtime, fields['action'], None)


@pytest.mark.asyncio
async def test_actual_teacher_query_reply_then_wam_proposal(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend, tree=True)
    from oeh_policy.memory.task_tree_runtime import ensure_tree
    tree = ensure_tree(runtime, packet)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    calls = []
    async def scripted_call(packet):
        if not calls:
            result = envelope(query(packet), {'node_id': 'current', 'revision': 1}, mutation([prepare()]))
        else:
            await TeacherBrain._call(brain, packet)
            text = json.dumps(client.bodies[-1])
            assert 'wam_query_response' in text and 'student_proposal' in text
            result = envelope(action(packet, 'wam', runtime.review.candidate_id),
                              {'node_id': tree.current_id, 'revision': tree.revision})
        calls.append(result)
        return {'call_id': f'c{len(calls)}', 'arguments': json.dumps(result)}
    brain._call = AsyncMock(side_effect=scripted_call)
    async def propose(ctx, packet, decision, assessment):
        assert decision['mode'] == 'student'  # Same executor, not a second WAM model.
        assert backend.calls == 1 and len(calls) == 2
        runtime.review.finished[packet['request_id']] = 'executed'
    brain._propose = AsyncMock(side_effect=propose)
    await brain._decide(None, packet, [])
    assert brain._propose.await_count == 1
    assert len(tree.state['attempts']) == 1  # The query is not a motion attempt.
    tree.state['revision'] += 1
    with pytest.raises(ValueError, match='leaf/revision'):
        planner.check_candidate(runtime, runtime.review.candidate_id,
                                {'node_id': tree.current_id, 'revision': tree.revision})


@pytest.mark.asyncio
@pytest.mark.parametrize('expired', [True, False])
async def test_native_candidate_expiry_does_not_spend_invalid_input_budget(
        tmp_path, config, observation, backend, expired):
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime.cfg['review']['teacher']['max_invalid'] = 1
    brain = TeacherBrain(runtime, client=RecordingClient())
    calls = []
    async def scripted_call(current):
        index = len(calls)
        if index < 3:
            runtime.review.candidate_id = f'fresh-{index}'
            runtime.planner_candidate = {'stamp': planner.stamp(runtime), 'binding': None}
            chosen = runtime.review.candidate_id if expired else 'wrong-id'
            value = action(current, 'wam', chosen)
            if expired:
                runtime.gate.step += 1  # Native progress while the teacher thinks.
        else:
            value = action(current)
        calls.append(value)
        return {'call_id': f'c{index}', 'arguments': json.dumps(envelope(value))}
    brain._call = AsyncMock(side_effect=scripted_call)
    brain._propose = AsyncMock(return_value=None)
    if expired:
        await brain._decide(None, packet, [])
        assert brain.invalid == 0 and len(calls) == 4
        assert brain.summary()['stale_candidate_responses'] == 3
        assert brain._propose.await_count == 1
        assert brain._propose.call_args.args[2]['mode'] == 'eef'
        assert sum(e[0] == 'planner_candidate_expired' for e in runtime.events) == 3
        assert not any(e[0] == 'teacher_invalid' for e in runtime.events)
    else:
        with pytest.raises(RuntimeError, match='1 invalid'):
            await brain._decide(None, packet, [])
        assert brain.invalid == 1 and len(calls) == 1
        brain._propose.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,expired', [('student', False), ('student', True), ('hold', False)])
async def test_actual_admission_freshness_and_hold_finish_packet(tmp_path, config, observation, backend, mode, expired):
    runtime, packet = setup(tmp_path, config, observation, backend)
    if mode == 'student':
        await planner.query_wam(runtime, query(packet), packet, None)
    params = {'candidate_id': runtime.review.candidate_id, 'observation_id': runtime.review.observation_id,
              'mode': mode, 'steps': 1, 'reason': 'selected motion'}
    runtime.fast_request = None
    runtime.task_tree = None
    runtime.takeover = None
    runtime.review.window.set()
    runtime.review.ready = asyncio.get_running_loop().create_future()
    done = asyncio.get_running_loop().create_future(); done.set_result({'executed_steps': 1})
    runtime.gate.offer = Mock(return_value=done)
    runtime.gate.deadline = None
    if expired:
        runtime.gate.step += 1
    plugin = MotionPlugin.__new__(MotionPlugin); plugin.runtime = runtime
    ctx = SimpleNamespace(cancelled=asyncio.Event(), heartbeat=lambda: None, trace_id='t', exec_id='e')
    if expired:
        with pytest.raises(ValueError, match='expired'):
            await plugin._act_review(params, ctx)
        runtime.gate.offer.assert_not_called()
    else:
        assert await plugin._act_review(params, ctx) == {'executed_steps': 1}
        assert runtime.review.packet is None
        assert runtime.review.previous['mode'] == mode
        assert runtime.review.counters['decisions'] == 1


@pytest.mark.asyncio
async def test_timeout_does_not_reuse_inflight_backend_or_execute_late_rows(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime.cfg['review'].update(call_seconds=.02, hold_reserve_s=.01)
    release = threading.Event()
    original = backend.get_action
    def delayed():
        release.wait(2)
        return original()
    backend.get_action = delayed
    try:
        result = await planner.query_wam(runtime, query(packet), packet, None)
        assert result['status'] == 'failed' and result['error_type'] == 'TimeoutError'
        with pytest.raises(ValueError, match='still settling'):
            await planner.query_wam(runtime, query(packet, 'q2'), packet, None)
    finally:
        release.set()
        await runtime.planner_wam_pending
    assert runtime.planner_candidate is None and runtime.review.candidate == []
    runtime.gate.stop.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_first_row_never_publishes_executable_candidate(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    backend.get_action = lambda: [[float('nan')] * 16]
    reply = await planner.query_wam(runtime, query(packet), packet, None)
    assert reply['status'] == 'no_admissible_rows' and reply['proposed_steps'] == 0
    assert reply['returned_steps'] == 1 and 'candidate_id' not in reply
    assert runtime.planner_candidate is None and runtime.review.candidate == []
    assert packet['planner']['wam_status'] == 'no_admissible_rows'
    with pytest.raises(ValueError, match='exact current'):
        planner.check_candidate(runtime, runtime.review.candidate_id, None)
    assert (await planner.query_wam(runtime, query(packet), packet, None)) == reply
    runtime.gate.stop.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_tail_retains_only_valid_executable_prefix(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    original = backend.get_action
    backend.get_action = lambda: [original()[0], [float('nan')] * 16]
    reply = await planner.query_wam(runtime, query(packet), packet, None)
    assert reply['status'] == 'proposed'
    assert reply['returned_steps'] == 2 and reply['proposed_steps'] == 1
    assert len(runtime.review.candidate) == packet['student_proposal']['rows'] == 1
    planner.check_candidate(runtime, reply['candidate_id'], None)
    runtime.gate.stop.assert_not_called()


@pytest.mark.asyncio
async def test_failed_native_observation_never_reaches_wam(tmp_path, config, observation, backend):
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime.planner_observation_error = True
    with pytest.raises(ValueError, match='native observation failed'):
        await planner.query_wam(runtime, query(packet), packet, None)
    assert backend.calls == 0


@pytest.mark.asyncio
async def test_failed_replacement_clears_old_candidate_guard_and_requested_subgoal(
        tmp_path, config, observation, backend):
    from oeh_policy.review_guard import ReviewGuard, validate_guard
    runtime, packet = setup(tmp_path, config, observation, backend)
    runtime.guard = ReviewGuard(validate_guard({'enforce': True, 'release_check': 2, 'grip_note': True}), 2)
    runtime.planner_guard_base = copy.deepcopy(runtime.guard)
    original = backend.get_action
    def release_proposal():
        rows = original()
        rows[1]['left_ee_joint_state'][0] = .9
        return rows
    backend.get_action = release_proposal
    first = await planner.query_wam(runtime, query(packet), packet, None)
    assert first['status'] == 'proposed'
    # The actual returned proposal opens the held left fingers on its second row.
    assert packet['review_guard']['release_rows'] == {'left': 1, 'right': None}
    backend.get_action = Mock(side_effect=RuntimeError('backend unavailable'))
    second = await planner.query_wam(runtime, query(packet, 'q2', 'different current approach'), packet, None)
    assert second['status'] == 'failed' and packet['student_proposal']['rows'] == 0
    assert packet['review_guard']['release_rows'] == {'left': None, 'right': None}
    assert packet['student_instruction']['current_subgoal'] == 'different current approach'
    assert runtime.guard.packets == 1 and runtime.guard.gripper_changes == 0
    assert runtime.planner_candidate is None
    with pytest.raises(ValueError, match='exact current'):
        planner.check_candidate(runtime, first['candidate_id'], None)


def test_real_configuration_and_identity_use_planner_prompt(tmp_path, config, backend, monkeypatch):
    from oeh_policy import stmem_runtime
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    kernel = tmp_path / 'kernel-fixture'; kernel.write_text('identity only')
    cfg.update(mode='planner', kernel=str(kernel), semmem={'policy': 'hierarchical-policy'},
        stmem={**{key: '/fixture' for key in ('python', 'da3_checkpoint', 'sam3_checkpoint', 'calibration_file')},
               'labels': ['object'], 'perception_seconds': .5})
    monkeypatch.setattr(stmem_runtime, 'SpatialWorkerClient', lambda runtime: SimpleNamespace())
    runtime = Runtime(cfg, backend)
    from oeh_policy.contracts import digest
    assert runtime.identity['review']['teacher_prompt']['prompt_sha256'] == digest(runtime_prompt(runtime))
    assert runtime.cfg['experiment_variant'] == 'planner-stmem-semmem'
    assert runtime.memory is not None and runtime.stmem is not None
    from oeh_eval.matrix_emit import model_call_seconds
    assert model_call_seconds(runtime.cfg) == 18
    cfg['review']['guard'] = {'enforce': True, 'handback_failed': 3}
    with pytest.raises(ValueError, match='handback'):
        validate_config(cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize('active', [False, True])
async def test_planner_staged_reset_keeps_contract_and_current_candidate(tmp_path, active):
    from test_stage_reset_policy import setup as stage_setup, ready, control
    runtime, packet, client, _ = stage_setup(tmp_path)
    runtime.cfg['mode'] = 'planner'
    if active:
        runtime.cfg['active_view'] = {'execution':'bounded_eef'}
        runtime.view_plans = {'plan': {'status':'proposed','cap':object()}}
    runtime.gate = SimpleNamespace(step=0)
    runtime.planner_packet_stamp = planner.stamp(runtime)
    packet['planner'] = {'owner': 'primary_llm', 'wam_status': 'not_queried'}
    runtime.memory.observe(packet, {})
    brain = TeacherBrain(runtime, client=client)
    controller, call_id = await ready(brain, packet)
    from oeh_policy.memory.task_tree_runtime import source
    runtime.task_tree.update(mutation([prepare()]), source=source(packet, 'prepare'))
    binding = {'node_id': runtime.task_tree.current_id, 'revision': runtime.task_tree.revision}
    runtime.review.candidate_id = packet['candidate_id'] = 'fixture-current-candidate'
    runtime.planner_candidate = {'stamp': planner.stamp(runtime), 'binding': binding}
    runtime.memory.observe(packet, {})
    planner.check_candidate(runtime, packet['candidate_id'], binding)
    await controller.dispatch_actions(brain, control(packet), packet, call_id, {'count': 0}, 4)
    assert 'primary LLM owns' in brain.prompt
    assert 'query_wam' in json.dumps(brain.tool)
    assert runtime.context_recovery_pending
    await brain._call(packet)
    assert not runtime.context_recovery_pending
    planner.check_candidate(runtime, packet['candidate_id'], binding)
    assert brain.calls == 3 and brain.tokens['input'] == 300
    if active:
        assert runtime.view_plans['plan']['status'] == 'context_reset'
        assert 'cap' not in runtime.view_plans['plan']
        assert 'Active observation (opt-in bounded EEF' in brain.prompt
        assert 'Active camera allocation, view planning and new multiview depth estimators are not yet available' not in brain.prompt
    assert 'EEF descent and temporary upright support do not establish pin entry' in brain.prompt


@pytest.mark.asyncio
@pytest.mark.skipif(not __import__('os').environ.get('OEH_TEST_KERNEL'), reason='explicit real kernel required')
@pytest.mark.parametrize('choice', ['eef', 'wam', 'hold', 'wam_after_hold', 'observe', 'eef_post_query', 'eef_feedback'])
async def test_real_kernel_planner_lifecycle(tmp_path, config, observation, backend, monkeypatch, choice):
    """Real SDK/kernel/admission/receipt, synthetic perception/models; no GPU or API."""
    from oeh_policy import stmem_runtime
    from oeh_policy.robodojo_clock import RoboDojoClock
    from oeh_policy.contracts import CAMERAS
    from test_task_tree_runtime import text_packages
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    cfg.update(mode='planner', wall_seconds=60, semmem={'policy': 'hierarchical-policy'},
        stmem={**{key: '/fixture' for key in ('python', 'da3_checkpoint', 'sam3_checkpoint', 'calibration_file')},
               'labels': ['object'], 'perception_seconds': .5})
    delayed = choice == 'wam_after_hold'
    post_query = choice == 'eef_post_query'
    endpoint_feedback = choice == 'eef_feedback'
    if endpoint_feedback:
        cfg['review']['executed_endpoint_feedback'] = True
        choice = 'eef'
    choice = 'eef' if post_query else choice
    choice = 'wam' if delayed else choice
    if choice == 'observe':
        from test_multiview import capture as view_capture
        cfg['active_view']={'execution':'bounded_eef','translation_m':.01,'rotation_rad':.05}
        for v in view_capture()['views']:
            observation['vision'][v['camera']]={'color':v['rgb'], 'stmem_calibration':v['calibration']}
        observation['state']['right_ee_joint_state'][0]=1.

    class SpatialFixture:
        def __init__(self, runtime):
            self.last_context = {'entities': [], 'snapshot_time': 0., 'sample_index': 0}
            self.calibration = {camera: {'source': 'fixture'} for camera in CAMERAS}
        async def start(self): pass
        async def close(self): pass
        async def observe(self, now):
            self.last_context = {'entities': [], 'snapshot_time': now,
                                 'sample_index': self.last_context['sample_index'] + 1}
            return copy.deepcopy(self.last_context)
        async def read_snapshot(self):
            return {'status': 'ok', 'snapshot': copy.deepcopy(self.last_context)}
        async def read_scene_frame(self, **kwargs): return None

    class Client:
        def __init__(self): self.closed = threading.Event(); self.bodies = []
        def preflight(self): return {'status': 'synthetic_ok'}
        def close(self): self.closed.set()
        def create(self, body):
            self.bodies.append(copy.deepcopy(body))
            if delayed and len(self.bodies) == 1:
                __import__('time').sleep(2.3)  # Native caller receives one hold; LLM call is not cancelled.
            packages = text_packages(body)
            p = [x['state_context']['framework_context'] for x in packages if 'state_context' in x][-1]
            if endpoint_feedback and len(self.bodies) > 1:
                feedback = p['executed_endpoint_feedback']
                assert feedback['status'] == 'matched_observation'
                assert feedback['end_native_step'] == p['native_step'] == 1
                assert all(arm['position_error_m'] == pytest.approx(0.) for arm in feedback['arms'].values())
            sem = [x['semantic_context'] for x in packages if 'semantic_context' in x][-1]
            binding = {'node_id': sem['current_node_id'], 'revision': sem['revision']}
            update = None
            if sem['revision'] == 0:
                update = mutation([prepare()]); binding['revision'] = 1
            if choice == 'observe':
                if not getattr(runtime,'view_plans',{}):
                    result=envelope(dict(kind='query_view',request_id=p['request_id'],observation_id=p['observation_id'],
                        query_id='v1',arm='right',camera='cam_head',pixel=[28,21],depth_range_m=[.4,.6],
                        goal='coverage',max_motion_steps=1,free_arm_evidence='Synthetic empty arm fixture.',
                        reason='Improve the target view.'),binding,update)
                else:
                    ident,plan=list(runtime.view_plans.items())[-1]
                    assert ident in json.dumps(body)
                    result=envelope(dict(request_id=p['request_id'],mode='observe',plan_id=ident,steps=plan['steps'],
                        reason='Execute the chosen observation.',assessment=assessment(first=True,intent='uncertain')),binding,update)
            elif choice == 'wam' and p['student_proposal']['rows'] == 0:
                assert backend.calls == 0
                result = envelope(query(p), binding, update)
            elif post_query and len(self.bodies) > 1:
                assert backend.calls == 1 and p['student_proposal']['rows'] > 0
                result = envelope(action(p, 'wam', p['candidate_id']), binding, update)
            else:
                result = envelope(action(p, choice, p['candidate_id'] if choice == 'wam' else None), binding, update)
                if post_query:
                    result['after_action'] = [{k: v for k, v in query(p).items() if k != 'request_id'}]
            return {'id': str(len(self.bodies)), 'usage': {'input_tokens': 100, 'output_tokens': 5},
                'output': [{'type': 'function_call', 'name': 'robodojo_execute',
                            'call_id': f'c{len(self.bodies)}', 'arguments': json.dumps(result)}]}, []

    monkeypatch.setattr(stmem_runtime, 'SpatialWorkerClient', SpatialFixture)
    client = Client()
    runtime = Runtime(cfg, backend, teacher_model=client)
    sim = SimpleNamespace(_sim_step_counter=0, physics_dt=.04)
    clock = RoboDojoClock(SimpleNamespace(sim=sim))
    try:
        await runtime.start()
        observation['simulation_clock'] = clock.sample()
        await runtime.update_obs(observation)
        assert backend.calls == 0 and backend.updates == []
        for native_call in range(2 if delayed or post_query or endpoint_feedback else 1):
            rows = await runtime.get_action()
            assert len(rows) == 1
            for row in rows:
                ticket = await runtime.before_action(row)
                observation['state'].update(copy.deepcopy(row))
                sim._sim_step_counter += 1
                await runtime.after_action(ticket, row, observation['state'], False, simulation_clock=clock.sample())
                observation['simulation_clock'] = clock.sample()
                await runtime.update_obs(observation)
            if not delayed or native_call == 1:
                for _ in range(100):
                    if runtime.review.previous is not None and (not (post_query or endpoint_feedback) or runtime.review.previous['decision'] == native_call): break
                    await asyncio.sleep(.01)
        assert runtime.review.previous['mode'] == ('student' if choice == 'wam' or post_query else choice)
        assert runtime.review.previous['source'] == 'teacher'
        assert runtime.review.previous['executed_steps'] == 1
        assert backend.calls == int(choice == 'wam' or post_query)
        assert len(client.bodies) == (3 if delayed else 2 if choice in ('wam','observe') or post_query or endpoint_feedback else 1)
        assert runtime.gate.step == (2 if delayed or post_query or endpoint_feedback else 1) and runtime.review.packet is None
        assert runtime.review.counters['fallback_steps'] == 0
        if delayed:
            assert runtime.review.counters['hold_steps'] == 1
            assert any(event['kind'] == 'planner_observation_refreshed' for event in runtime.events)
    finally:
        await runtime.close('synthetic_test_complete')
