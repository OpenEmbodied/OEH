"""Main-LLM adjunct routing, actual submitted context, and single-leaf execution binding."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
import threading

import pytest
from jsonschema import validate

from oeh_policy.teacher import TeacherBrain, runtime_tool
from oeh_policy.task_tree_runtime import ensure_tree
from test_task_tree import goal, prepare, split, replan, complete, tree, update, SOURCE
from test_review_mode import assessment


def make_runtime(tmp_path, *, bounded=False, budget=False, api="openai_responses"):
    teacher = {"api": api, "model": "fixture", "reasoning_effort": "low", "max_invalid": 4}
    if bounded:
        from oeh_policy.input_context import validate as validate_input_context
        teacher["input_context"] = validate_input_context({"main_call_input_limit": 50000, "main_call_limit": 40})
    review = {"teacher": teacher}
    if budget:
        review["llm_token_budget"] = {"limit": 7000000, "reference_steps": 700,
            "output_reserve": 100, "unknown_input_reserve": 100}
    events = []
    state = SimpleNamespace(images=[], previous=None, closed=lambda _: False)
    runtime = SimpleNamespace(cfg={"mode": "review-stmem", "review": review,
        "stmem": {"max_query_calls": 4}, "semmem": {"policy": "task-tree", "max_depth": 5}},
        episode_id="episode", output=tmp_path, closed=False,
        contract=SimpleNamespace(benchmark="robodojo", review_cameras=("head", "left", "right")),
        method=SimpleNamespace(arms=("left", "right"), gripper=True,
            limits={"student_max_steps": 3, "correction_max_steps": 3, "home_max_steps": 3}),
        review=state, final_home_steps=0, review_guard_refusal=lambda *a: None,
        stmem=SimpleNamespace(last_context={"entities": []}, query=AsyncMock(return_value={"status": "ok"})),
        emit=lambda *args: events.append(args))
    from oeh_policy.memory.episode_memory import EpisodeMemory
    runtime.memory = EpisodeMemory(tmp_path / 'fixture-memory')
    runtime.memory.observe(packet(), {})
    runtime.stmem.committed_context = {'entities': []}
    async def snapshot():
        return {'status': 'ok', 'snapshot': copy.deepcopy(runtime.stmem.committed_context)}
    runtime.stmem.read_snapshot = snapshot
    runtime.stmem.read_scene_frame = AsyncMock(return_value={'status': 'not_observed', 'snapshot': None})
    runtime.events = events
    return runtime


def packet():
    return {"request_id": "r", "decision": 1, "sim_time_s": 1., "observation_id": "image-1",
            "instruction": "original task", "student_proposal": {"rows": 3}, "spatial_context": {"entities": []}}


def action():
    return {"request_id": "r", "mode": "student", "steps": 1, "reason": "Approach only current target.",
            "assessment": assessment(),
            "edit": {arm: {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0],
                            "gripper": "keep"} for arm in ("left", "right")},
            "target": {arm: {"position": [0, 0, .8], "quaternion_wxyz": [1, 0, 0, 0],
                              "gripper_closed": False} for arm in ("left", "right")}}


def envelope(*, ops=None, binding=None, execute=True, query=None):
    return {"action": action() if execute else None, "stmem_working_set": None, "memory_update": None,
            "memory_query": query or [], "semmem_update": ops, "task_binding": binding}


def mutation(ops, revision=0, uid="u"):
    return {"update_id": uid, "expected_revision": revision, "operations": ops}


def setup_brain(tmp_path):
    runtime = make_runtime(tmp_path)
    ensure_tree(runtime, packet())
    brain = TeacherBrain.__new__(TeacherBrain)
    brain.runtime = runtime
    brain.cfg = {}; brain.calls = 0; brain.invalid = 0; brain.views = 3
    brain.arms = ("left", "right"); brain.gripper = True
    brain.conversation = SimpleNamespace(add_packet=lambda *args: None, add_error=lambda *args: None)
    async def propose(*args): runtime.review.closed = lambda _: True
    brain._propose = AsyncMock(side_effect=propose)
    return brain


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_tree_updates_and_queries_can_accompany_robot_action_or_be_standalone(tmp_path, standalone):
    brain = setup_brain(tmp_path)
    query = [{"query_id": "tree", "query": {"kind": "task_tree_query", "operation": "children", "node_id": "task-0"}}]
    first = envelope(ops=mutation([split(goal("A", True), goal("B"))]),
        binding=None if standalone else {"node_id": "task-1", "revision": 1}, execute=not standalone, query=query)
    validate(first, runtime_tool(brain.runtime)["parameters"])
    answers = [{"call_id": "main-1", "arguments": json.dumps(first)}]
    if standalone:
        answers.append({"call_id": "main-2", "arguments": json.dumps(envelope(
            binding={"node_id": "task-1", "revision": 1}))})
    brain._call = AsyncMock(side_effect=answers)
    await brain._decide(None, packet(), [])
    assert brain._propose.await_count == 1
    assert brain._call.await_count == (2 if standalone else 1)
    assert brain.runtime.stmem.query.await_count == 0
    assert brain.runtime.task_tree.revision == 1
    assert len(brain.runtime.task_tree.state["attempts"]) == 1
    assert next(iter(brain.runtime.task_tree.state["attempts"].values()))["status"] == "result_unknown"
    reply = brain.memory_replies[1][0]["memory_query_response"]
    assert reply["query_id"] == "tree" and len(reply["result"]["nodes"]) == 2
    assert brain.invalid == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["stale_update", "wrong_binding", "unprepared", "double_complete"])
async def test_invalid_dependent_action_never_proposed(tmp_path, failure):
    brain = setup_brain(tmp_path)
    if failure == "stale_update":
        bad = envelope(ops=mutation([prepare()], revision=4), binding={"node_id": "task-0", "revision": 1})
    elif failure == "wrong_binding":
        bad = envelope(ops=mutation([prepare()]), binding={"node_id": "task-0", "revision": 0})
    elif failure == "double_complete":
        bad = envelope(ops=mutation([split(goal("a", True), goal("b", True)), complete(), complete()]),
                       binding={"node_id": "task-0", "revision": 1})
    else:
        bad = envelope(binding={"node_id": "task-0", "revision": 0})
    brain.conversation.add_error = lambda *args: setattr(brain.runtime.review, "closed", lambda _: True)
    brain._call = AsyncMock(return_value={"call_id": "bad", "arguments": json.dumps(bad)})
    await brain._decide(None, packet(), [])
    assert brain._propose.await_count == 0 and brain.invalid == 1
    assert brain.runtime.task_tree.state["attempts"] == {}


@pytest.mark.asyncio
async def test_mixed_spatial_and_tree_queries_deliver_independent_errors_without_blocking_action(tmp_path):
    brain = setup_brain(tmp_path)
    queries = [{"query_id": "bad-tree", "query": {"kind": "task_tree_query", "operation": "chain", "node_id": "missing"}},
               {"query_id": "spatial", "query": {"kind": "memory_query", "operation": "snapshot"}}]
    brain._call = AsyncMock(return_value={"call_id": "main", "arguments": json.dumps(envelope(
        ops=mutation([prepare()]), binding={"node_id": "task-0", "revision": 1}, query=queries))})
    await brain._decide(None, packet(), [])
    assert brain._propose.await_count == brain.runtime.stmem.query.await_count == 1
    assert brain.memory_replies[1][0]["memory_query_response"]["result"]["status"] == "query_failed"


class RecordingClient:
    def __init__(self, responses=()):
        self.closed = threading.Event(); self.bodies = []; self.responses = list(responses)
    def create(self, body):
        self.bodies.append(copy.deepcopy(body))
        index = len(self.bodies)
        data = {"id": str(index), "usage": {"input_tokens": 100, "output_tokens": 5},
                "output": [{"type": "function_call", "name": "robodojo_execute", "call_id": f"call-{index}",
                            "arguments": json.dumps(envelope(execute=False,
                                query=[{"query_id": "tree", "query": {"kind": "task_tree_query", "operation": "subtree", "node_id": "task-0"}}]))}]}
        if self.responses:
            data.update(self.responses.pop(0))
        return data, []


def text_packages(body):
    results = []
    for item in body["input"]:
        for part in item.get("content", item.get("output", [])) if isinstance(item.get("content", item.get("output", [])), list) else []:
            if part.get("type") == "input_text":
                try: results.append(json.loads(part["text"]))
                except ValueError: pass
    return results


@pytest.mark.asyncio
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("budget", [False, True])
async def test_actual_first_model_body_contains_contract_tools_full_tree_and_queues(tmp_path, bounded, budget):
    runtime = make_runtime(tmp_path, bounded=bounded, budget=budget)
    client = RecordingClient()
    ensure_tree(runtime, packet())
    brain = TeacherBrain(runtime, client=client)
    await brain._call(packet())
    body = client.bodies[0]
    from oeh_policy.llm_contract import interaction_contract
    assert interaction_contract(task_tree=True) in brain.prompt
    # Check the request actually sent, not only the prompt saved on the brain.
    assert interaction_contract(task_tree=True) in body["input"][0]["content"]
    assert 'resolved once after this envelope' in body["input"][0]["content"]
    assert "First-response decomposition is recommended, not compulsory" in body["input"][0]["content"]
    assert 'the first unfinished smallest subgoal must have a directly assessable achievement condition' in body['input'][0]['content']
    assert 'This timeline is a helper after context compression or reset' in body['input'][0]['content']
    assert "root MUST become non-leaf" not in body["input"][0]["content"]
    assert "missing TaskSpec rules stay unknown" in body["input"][0]["content"]
    assert "semmem_update" in body["tools"][0]["parameters"]["properties"]
    queries = body["tools"][0]["parameters"]["properties"]["memory_query"]["items"]["properties"]["query"]["anyOf"]
    assert any(q["properties"]["operation"]["enum"] == ["frame_calibration"] for q in queries)
    packages = [p["semantic_context"] for p in text_packages(body) if "semantic_context" in p]
    assert packages[-1]["partial_tree"][0][0]["subgoal"] == "original task"
    assert "TaskQueues" not in packages[-1] and "TaskTree" not in packages[-1]
    assert packages[-1]["partial_tree"][0][0]["subgoal"] == "original task"
    assert packages[-1]["revision"] == 0


@pytest.mark.asyncio
async def test_compaction_and_thread_changes_force_full_recovery_before_accepting_action(tmp_path):
    runtime = make_runtime(tmp_path)
    ensure_tree(runtime, packet())
    update(runtime.task_tree, split(goal("A", True), goal("B")))
    update(runtime.task_tree, replan(1, [goal("new", True)]))
    client = RecordingClient([
        {"codex": {"thread_id": "one", "native_items": [{"event": "thread/compacted"}]}},
        {"codex": {"thread_id": "one", "native_items": []}},
        {"codex": {"thread_id": "two", "native_items": []}},
        {"codex": {"thread_id": "two", "native_items": []}}])
    brain = TeacherBrain(runtime, client=client)
    await brain._call(packet())
    assert brain.task_tree_discard_response
    brain.task_tree_discard_response = False
    await brain._call(packet())
    recovered = [p["semantic_context"] for p in text_packages(client.bodies[-1]) if "semantic_context" in p][-1]
    assert recovered["TaskTree"] == runtime.task_tree.model_tree_rows()
    assert recovered["TaskQueues"] == runtime.task_tree.model_queue_rows()
    assert any(n.get("event_type") == "failed_replan" for row in recovered["TaskTree"] for n in row)
    await brain._call(packet())
    assert brain.task_tree_discard_response
    await brain._call(packet())
    recovered = [p["semantic_context"] for p in text_packages(client.bodies[-1]) if "semantic_context" in p][-1]
    assert recovered["TaskTree"] == runtime.task_tree.model_tree_rows()
    assert recovered["TaskQueues"] == runtime.task_tree.model_queue_rows()


def test_task_tree_schema_is_opt_in_and_does_not_offer_legacy_semantic_query(tmp_path):
    runtime = make_runtime(tmp_path)
    params = runtime_tool(runtime)["parameters"]
    assert "semmem_update" in params["required"] and "task_binding" in params["required"]
    branches = params["properties"]["action"]["anyOf"]
    assert not any(b.get("properties", {}).get("kind", {}).get("enum") == ["semantic_query"] for b in branches)
    runtime.cfg.pop("semmem")
    assert "semmem_update" not in runtime_tool(runtime)["parameters"]["properties"]


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("budget", [False, True])
@pytest.mark.parametrize("policy", ["base-policy", "hierarchical-policy"])
@pytest.mark.parametrize("observe_only", [False, True])
def test_prestarted_codex_first_thread_has_current_tree_contract_and_schema(tmp_path, bounded, budget, policy, observe_only):
    from oeh_policy.codex_teacher import CodexClient
    from oeh_policy.llm_contract import interaction_contract
    runtime = make_runtime(tmp_path, bounded=bounded, budget=budget, api="codex_app_server")
    runtime.cfg["semmem"] = {"policy": policy}
    if observe_only:
        from oeh_policy.input_context import validate as input_config
        runtime.cfg['review']['teacher']['input_context'] = input_config({'enforce_budget': False})
    client = CodexClient.__new__(CodexClient)
    client.prompt = "stale warm-up"; client.thread_id = None
    client.cfg = runtime.cfg["review"]["teacher"]; client.workdir = tmp_path
    calls = []
    client.server = SimpleNamespace(request=lambda method, params, timeout: (
        calls.append((method, params)) or {"thread": {"id": "first", "path": "fixture"},
                                        "model": "fixture", "reasoningEffort": "low"}))
    brain = TeacherBrain(runtime, client=client)
    if observe_only:assert brain.input_ledger is None
    client._open_thread()
    assert calls[0][0] == "thread/start"
    assert calls[0][1]["baseInstructions"] == brain.prompt
    assert interaction_contract(task_tree=policy == "hierarchical-policy") in calls[0][1]["baseInstructions"]
    initial_planning = "Decompose useful ordered subgoals only along current/first-child path"
    assert (initial_planning in calls[0][1]["baseInstructions"]) == (policy == "hierarchical-policy")
    for mechanism in ('the first unfinished smallest subgoal must have a directly assessable achievement condition',
                      'This timeline is a helper after context compression or reset'):
        assert (mechanism in calls[0][1]['baseInstructions']) == (policy == 'hierarchical-policy')
    assert "stale warm-up" not in brain.prompt
    schema = json.loads((tmp_path / "teacher/tool.json").read_text())["parameters"]
    assert ("semmem_update" in schema["required"]) == (policy == "hierarchical-policy")
    assert ("task_binding" in schema["properties"]) == (policy == "hierarchical-policy")


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", [{"event": "thread/compacted"}, {"item": "contextCompaction", "status": None}])
async def test_compacted_turn_output_is_not_executed_and_recovery_gets_full_tree(tmp_path, marker):
    runtime = make_runtime(tmp_path)
    ensure_tree(runtime, packet())
    update(runtime.task_tree, prepare())
    motion = envelope(binding={"node_id": "task-0", "revision": 1})
    output = lambda cid: [{"type": "function_call", "name": "robodojo_execute", "call_id": cid,
                          "arguments": json.dumps(motion)}]
    client = RecordingClient([
        {"codex": {"thread_id": "one", "native_items": [marker]}, "output": output("discard")},
        {"codex": {"thread_id": "one", "native_items": []}, "output": output("accepted")}])
    brain = TeacherBrain(runtime, client=client)
    async def propose(*args): runtime.review.closed = lambda _: True
    brain._propose = AsyncMock(side_effect=propose)
    await brain._decide(None, packet(), [])
    assert brain._propose.await_count == 1 and brain.calls == 2
    assert set(runtime.task_tree.state["attempts"]) == {"accepted"}
    packages = text_packages(client.bodies[-1])
    recovery = [p["semantic_context"] for p in packages if "semantic_context" in p][-1]
    assert recovery["TaskTree"][0][0]["subgoal"] == "original task"
    assert recovery["revision"] == runtime.task_tree.revision
    assert runtime.task_action_binding is None


def test_full_runtime_has_only_task_tree_and_no_task_native_instance(config, tmp_path, backend, monkeypatch):
    from oeh_policy.runtime import Runtime
    from oeh_policy import stmem_runtime
    from test_review_mode import review_config
    cfg = review_config(config, tmp_path, "http://127.0.0.1:9/v1")
    kernel = tmp_path / "kernel-fixture"
    kernel.write_text("fixture identity only", encoding="utf-8")
    cfg.update(mode="review-stmem", kernel=str(kernel), semmem={"policy": "task-tree"},
        stmem={**{key: "/fixture" for key in ("python", "da3_checkpoint", "sam3_checkpoint", "calibration_file")},
               "labels": ["object"], "perception_seconds": .5})
    monkeypatch.setattr(stmem_runtime, "SpatialWorkerClient", lambda runtime: SimpleNamespace())
    runtime = Runtime(cfg, backend)
    assert runtime.cfg["semmem"] == {"policy": "hierarchical-policy", "max_depth": 5}
    assert not hasattr(runtime, "semmem") and runtime.task_tree is None
    ensure_tree(runtime, packet())
    assert runtime.task_tree.current_id == "task-0"
    assert runtime.task_tree.path.is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["missing_binding", "harness_bypass", "bound_teacher", "unrecovered_without_tree", "harness_unrecovered_without_tree", "episode_closed_without_tree"])
async def test_actual_admission_rechecks_current_leaf_before_offering_rows(tmp_path, scenario):
    import asyncio
    from unittest.mock import Mock
    from oeh_policy.runtime import MotionPlugin
    t = tree(tmp_path)
    update(t, prepare())
    loop = asyncio.get_running_loop()
    window = asyncio.Event(); window.set()
    state = SimpleNamespace(packet={"request_id": "r"}, candidate_id="c", observation_id="o",
        lock=asyncio.Lock(), window=window, ready=loop.create_future(), candidate=[{"row": 1}],
        finished={}, record=Mock())
    params = {"candidate_id": "c", "observation_id": "o", "mode": "student", "steps": 1}
    result = loop.create_future(); result.set_result({"executed_steps": 1})
    rows = Mock(return_value=[{"row": 1}]); offer = Mock(return_value=result)
    runtime = SimpleNamespace(review=state, fast_request=params if scenario in ("harness_bypass", "harness_unrecovered_without_tree") else None,
        ready=state.ready, task_tree=t, task_action_binding=None if scenario == "missing_binding" else
            {"node_id": "task-0", "revision": 1}, observation={"state": {}},
        method=SimpleNamespace(check_intent=lambda p: None, rows=rows, executed_rows=lambda *args: {}),
        gate=SimpleNamespace(stopped=False, offer=offer, deadline=100), emit=lambda *a: None, takeover=None)
    if "unrecovered_without_tree" in scenario:
        runtime.task_tree = None
        runtime.context_recovery_pending = True
    if scenario == "episode_closed_without_tree":
        runtime.task_tree = None
        runtime.closed = True
    plugin = MotionPlugin.__new__(MotionPlugin); plugin.runtime = runtime
    ctx = SimpleNamespace(cancelled=asyncio.Event(), heartbeat=lambda: None, trace_id="trace", exec_id="exec")
    if scenario == "bound_teacher":
        assert await plugin._act_review(params, ctx) == {"executed_steps": 1}
        assert offer.call_count == rows.call_count == 1
        assert t.current_id == "task-0" and t.state["nodes"]["task-0"]["status"] == "in_progress"
    else:
        with pytest.raises(RuntimeError if scenario == "episode_closed_without_tree" else ValueError):
            await plugin._act_review(params, ctx)
        offer.assert_not_called(); rows.assert_not_called()


@pytest.mark.asyncio
async def test_attempt_records_actual_proposal_result_not_previous_task_result(tmp_path):
    brain = setup_brain(tmp_path)
    brain.runtime.cfg["review"]["turn_seconds"] = 10
    brain.runtime.review.wait_window = AsyncMock()
    brain.runtime.review.assessments = {}
    brain.runtime.review.waiting = set()
    brain.runtime.review.previous = {"unrelated_old_result": True}
    brain._propose = TeacherBrain._propose.__get__(brain)
    p = packet(); p["candidate_id"] = "candidate"
    ctx = SimpleNamespace(propose=AsyncMock(return_value={"outcome": "executed", "executed_steps": 1}))
    brain._call = AsyncMock(return_value={"call_id": "actual", "arguments": json.dumps(envelope(
        ops=mutation([prepare()]), binding={"node_id": "task-0", "revision": 1}))})
    await brain._decide(ctx, p, [])
    record = brain.runtime.task_tree.state["attempts"]["actual"]
    assert record["result"] == {"outcome": "executed", "executed_steps": 1}
    assert record["status"] == "result_recorded"
    assert brain.runtime.task_tree.state["nodes"]["task-0"]["status"] == "in_progress"


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded', [False, True])
async def test_model_turn_receives_one_partial_tree_envelope_without_all_queues(tmp_path, bounded):
    runtime = make_runtime(tmp_path, bounded=bounded)
    t = ensure_tree(runtime, packet())
    update(t, split(goal('A', True), goal('B', True), goal('C', True)))
    update(t, complete())
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    p = packet(); p['semantic_context'] = t.context()
    # Initial partial is delivered once; an unchanged later turn carries current fields only.
    await brain._call(p)
    first_count = len([v for v in text_packages(client.bodies[-1]) if 'semantic_context' in v])
    closed = {'value': False}
    runtime.review.closed = lambda _: closed['value']
    real_create = client.create
    def create(body):
        result = real_create(body)
        closed['value'] = True
        return result
    client.create = create
    await brain._decide(None, p, [])
    packages = text_packages(client.bodies[-1])
    states = [v['semantic_context'] for v in packages if 'semantic_context' in v]
    assert len(states) == first_count + 1
    assert 'TaskQueues' not in states[-1] and 'TaskTree' not in states[-1]
    assert 'partial_tree' not in states[-1]
    assert states[-1]['current_node'] == 'B'
    assert states[-1]['current_task']['subgoal'] == 'B'
    framework = [v['state_context']['framework_context'] for v in packages if 'state_context' in v][-1]
    assert 'task_spec' in framework and 'episode_id' in states[-1]
    assert 'framework_context' not in states[-1]
    assert 'action_attempts' not in states[-1] and 'task_spec' not in states[-1]
    observed = [v for v in packages if 'student_proposal' in v]
    assert all('semantic_context' not in v and 'instruction' not in v and 'task_spec' not in v for v in observed)


def seed_scene(runtime, value, *, count=1, empty=False):
    """Explicit archived Memory image fixture; never use runtime.review image fallback."""
    import base64
    import io
    import hashlib
    from PIL import Image
    from oeh_policy.memory.memory_time import TIME_DOMAIN
    from oeh_policy.memory.stmem_frames import CAMERAS
    from oeh_policy.context.scene_images import materialize_scene_frame
    root = runtime.output / 'fixture-images'
    root.mkdir(exist_ok=True)
    buffer = io.BytesIO()
    Image.new('RGB', (4, 4), (34, 88, 144)).save(buffer, format='PNG')
    data = buffer.getvalue()
    (root / 'original.png').write_bytes(data)
    ref = value.get('scene_frame') or {'frame_id': 'fixture-frame', 'sim_time': value.get('sim_time_s', 1.)}
    row = {'frame_id': ref['frame_id'], 'sim_time': ref.get('sim_time', value.get('sim_time_s', 1.)),
        'time_domain': TIME_DOMAIN, 'cameras': {camera: {'status': 'ok', 'artifact': 'original.png',
            'sha256': hashlib.sha256(data).hexdigest(), 'size': [4, 4]} for camera in CAMERAS[:0 if empty else count]}}
    manifest = {'schema': 'oeh.stmem.frame_manifest.v1', 'status': 'ok', 'snapshot': row, 'artifact_root': str(root)}
    runtime.stmem.read_scene_frame = AsyncMock(return_value=manifest)
    value = copy.deepcopy(value)
    value['scene_frame'] = {**ref, 'sim_time': row['sim_time'], 'images': []}
    runtime.memory.observe(value, {})
    result = materialize_scene_frame(manifest, output_directory=runtime.output / 'teacher' / 'scene-images')
    if result.get('missing_images'):
        value['scene_frame']['missing_images'] = result['missing_images']
    return value, result.get('_image_items', [])
