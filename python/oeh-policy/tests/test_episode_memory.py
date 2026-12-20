"""Memory record ownership and candidate/admission/receipt provenance."""
import json
import pytest
from oeh_policy.memory.episode_memory import EpisodeMemory
from oeh_policy.memory.records import RecordStore
from oeh_policy.memory.task_desc import load_task_context
from oeh_policy.memory.memory_prompt import fixed_description
from oeh_policy.llm_contract import interaction_contract, module_description


def test_background_survives_later_packets_and_reload(tmp_path):
    memory = EpisodeMemory(tmp_path)
    packet = {"instruction": "imitate", "task_context": {"process": "observe"}, "sim_time_s": 0.}
    memory.observe(packet, {})
    packet["task_context"]["process"] = "changed outside"
    memory.observe({"instruction": "imitate", "sim_time_s": 1.}, {})
    assert memory.task_desc.get()["task_context"]["process"] == "observe"
    assert memory.task_desc.query()["total"] == 1
    restored = EpisodeMemory(tmp_path)
    assert restored.task_desc.get() == memory.task_desc.get()
    result = restored.task_desc.get(); result["instruction"] = "overwrite"
    assert restored.task_desc.get()["instruction"] == "imitate"


def test_state_snapshot_is_not_authority_and_excludes_images(tmp_path):
    memory = EpisodeMemory(tmp_path)
    packet = {"request_id": "r", "sim_time_s": .04, "images": ["bytes"], "spatial_context": {}}
    state = {"state": {"left_ee_pose": [1, 2, 3], "private_simulator_truth": 42}}
    memory.observe(packet, state)
    snap = memory.state_registry.latest()
    assert snap["time_s"] == .04
    assert snap["machine_state"] == {"left_ee_pose": [1, 2, 3]}
    assert "images" not in snap["framework"] and "spatial_context" not in snap["framework"]
    snap["machine_state"]["left_ee_pose"][0] = 9
    assert state["state"]["left_ee_pose"][0] == 1
    assert memory.state_registry.latest()["machine_state"]["left_ee_pose"][0] == 1


def test_action_stages_and_pagination(tmp_path):
    history = EpisodeMemory(tmp_path).action_history
    history.record("candidate", request_id="r", candidate_id="c", raw_actions=[1, 2])
    history.record("admitted", request_id="r", candidate_id="c", exec_id="e", proposed_rows=[1])
    assert history.query(stage="receipt")["records"] == []
    history.record("receipt", request_id="r", exec_id="e", receipt={"executed_steps": 0}, time_s=.4)
    history.record("candidate", request_id="other", raw_actions=[3])
    page = history.query(request_id="r", limit=2)
    assert [r["stage"] for r in page["records"]] == ["candidate", "admitted"]
    assert page["next_offset"] == 2
    assert history.query(request_id="r", offset=2)["records"][0]["evidence"]["receipt"]["executed_steps"] == 0
    assert EpisodeMemory(tmp_path).action_history.query()["total"] == 4
    with pytest.raises(ValueError): history.record("executed", request_id="r")


def test_atomic_rejection_and_query_bounds(tmp_path):
    store = RecordStore(tmp_path / "records.jsonl")
    with pytest.raises(ValueError): store.append({"bad": float("nan")}, time_s=1.)
    with pytest.raises(ValueError): store.append({}, time_s=-1)
    assert store.latest() is None and not store.path.exists()
    for options in ({"limit": 0}, {"limit": 129}, {"offset": -1}):
        with pytest.raises(ValueError): store.query(**options)


def test_module_description_uses_canonical_source(tmp_path):
    memory = EpisodeMemory(tmp_path)
    assert memory.query("module_desc", task_tree=True) == module_description(task_tree=True)
    assert all(part in interaction_contract(task_tree=True)
               for part in memory.query('module_desc', task_tree=True).split('\n\n'))
    assert "In review-stmem return" not in memory.query("module_desc", task_tree=True)
    assert fixed_description("hierarchical-policy") == memory.module_desc.get(task_tree=True)
    assert fixed_description("stmem") == memory.module_desc.get()
    with pytest.raises(ValueError): memory.query("unknown")


def test_legacy_background_rules(tmp_path):
    path = tmp_path / "task_context.json"
    path.write_text(json.dumps({"notes": {"imitate": "look"}, "no_arm_return": ["imitate"]}))
    assert load_task_context(path, "imitate_random") == {"task": "imitate", "process": "look", "requires_arm_return": False}
    assert load_task_context(path, "unknown") is None
    assert load_task_context(path, None) is None


def test_reserved_fields_cannot_bypass_validation(tmp_path):
    store = RecordStore(tmp_path / "records.jsonl")
    with pytest.raises(ValueError): store.append({"time_s": -20}, time_s=1)
    with pytest.raises(ValueError): store.append({"sequence": 42})
    assert store.latest() is None


def test_runtime_action_archive_failure_is_reported_not_raised(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from oeh_policy.runtime import Runtime
    runtime = Runtime.__new__(Runtime)
    runtime.memory = SimpleNamespace(action_history=SimpleNamespace(record=Mock(side_effect=OSError("full"))))
    runtime._packet_sim_time = lambda: .4
    runtime.emit = Mock()
    runtime._record_action_memory("admitted", request_id="r", exec_id="e")
    assert runtime.emit.call_args.args == ("memory_record_error", {
        "module": "action_history", "stage": "admitted", "request_id": "r", "error": "OSError"})
    runtime.emit.side_effect = OSError("event log also full")
    runtime._record_action_memory("receipt", request_id="r", exec_id="e")
    assert len(runtime.memory_record_errors) == 2


def test_unknown_clock_is_null_not_wall_time(tmp_path):
    from unittest.mock import Mock
    from oeh_policy.runtime import Runtime
    runtime = Runtime.__new__(Runtime)
    runtime.memory = EpisodeMemory(tmp_path)
    runtime._packet_sim_time = Mock(side_effect=ValueError("unknown"))
    runtime.emit = Mock()
    runtime._record_action_memory("interrupted", request_id="r")
    assert runtime.memory.action_history.latest()["time_s"] is None
    runtime.emit.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_archive", [False, True])
@pytest.mark.parametrize("mode", ["student", "hold"])
@pytest.mark.parametrize("post_receipt_error", [False, True])
async def test_gate_admission_receipt_and_archive_failure(tmp_path, fail_archive, mode, post_receipt_error):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock
    from oeh_policy.runtime import Runtime, MotionPlugin
    runtime = Runtime.__new__(Runtime)
    runtime.memory = EpisodeMemory(tmp_path)
    if fail_archive:
        runtime.memory.action_history.record = Mock(side_effect=OSError("full"))
    runtime._packet_sim_time = lambda: .8
    runtime.emit = Mock()
    runtime.executing = None
    runtime.fast_request = None
    runtime.closed = False
    runtime.takeover = None
    runtime.previous_receipt = None
    ready = asyncio.get_running_loop().create_future()
    done = asyncio.get_running_loop().create_future()
    done.set_result({"executed_steps": 1})
    window = asyncio.Event(); window.set()
    state = runtime.review = SimpleNamespace(lock=asyncio.Lock(), packet={"request_id": "r", "decision": 1},
        candidate_id="c", observation_id="o", window=window, ready=ready, candidate=[1, 2],
        finished={}, record=Mock(), previous={"stale": "previous action"})
    runtime.observation = {"state": {}}
    runtime.gate = SimpleNamespace(stopped=False, offer=Mock(return_value=done), deadline=100, stop=Mock())
    runtime.method = SimpleNamespace(check_intent=Mock(), rows=Mock(return_value=[1, 2]),
        executed_rows=Mock(return_value=[{"row": 1}, {"row": 2}]))
    ctx = SimpleNamespace(cancelled=asyncio.Event(), heartbeat=Mock(), exec_id="e", trace_id="trace")
    plugin = MotionPlugin.__new__(MotionPlugin); plugin.runtime = runtime
    params = {"mode": mode, "candidate_id": "c", "observation_id": "o"}
    if post_receipt_error:
        state.record.side_effect = ValueError("post-receipt bookkeeping failed")
        with pytest.raises(ValueError, match="post-receipt"):
            await plugin._act_review(params, ctx)
        assert ready.result() == [1, 2]
        if not fail_archive:
            records = runtime.memory.action_history.query()["records"]
            assert [r["stage"] for r in records] == ["admitted", "receipt", "interrupted"]
            assert records[-1]["evidence"]["actual_receipt_known"] is True
            assert records[1]["evidence"]["receipt"] == {"executed_steps": 1}
        return
    result = await plugin._act_review(params, ctx)
    assert result == {"executed_steps": 1}
    assert ready.result() == [1, 2]
    runtime.gate.stop.assert_not_called()
    if fail_archive:
        assert sum(args.args[0] == "memory_record_error" for args in runtime.emit.call_args_list) == 2
    else:
        records = runtime.memory.action_history.query()["records"]
        assert [row["stage"] for row in records] == ["admitted", "receipt"]
        assert records[1]["evidence"]["acknowledged_rows"] == [{"row": 1}]
        assert records[1]["evidence"]["mode"] == mode
        assert "stale" not in str(records)


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [None, [], {"unexpected": "output"}, [1, 2, 3]])
async def test_invalid_expert_output_is_archived_but_never_admitted(tmp_path, rows):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from oeh_policy.runtime import Runtime
    runtime = Runtime.__new__(Runtime)
    runtime.memory = EpisodeMemory(tmp_path)
    runtime._packet_sim_time = lambda: .4
    runtime.emit = Mock()
    runtime.cfg = {"model_id": "fixture", "max_chunk_steps": 2,
                   "review": {"call_seconds": 10, "hold_reserve_s": 1}}
    runtime.backend = SimpleNamespace()
    runtime.backend_input_sha256 = "fixture"
    runtime.contract = SimpleNamespace(review_chunk=lambda _: rows)
    runtime.review = SimpleNamespace(candidate_id=None)
    runtime.gate = SimpleNamespace(stop=Mock())
    with pytest.raises(ValueError, match="frozen horizon"):
        await runtime._review_candidate()
    runtime.gate.stop.assert_called_once_with("vla_chunk_invalid")
    history = runtime.memory.action_history.query()["records"]
    assert len(history) == 1 and history[0]["stage"] == "candidate"
    assert history[0]["evidence"]["raw_actions"] == rows
    assert history[0]["evidence"]["validation_status"] == "rejected_shape_or_horizon"
    assert "candidate_id" not in history[0]["evidence"]
    assert runtime.memory.action_history.query(stage="admitted")["records"] == []


def test_absent_task_keeps_legacy_short_circuit(monkeypatch):
    from oeh_policy import teacher
    def no_directory(*args):
        raise AssertionError("no task must not resolve benchmark resources")
    monkeypatch.setattr(teacher, "prompt_dir", no_directory)
    assert teacher.task_context(None, "unknown") is None
