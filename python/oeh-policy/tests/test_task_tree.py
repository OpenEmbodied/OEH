"""TaskTree state semantics; no model, perception worker, native simulator or counter."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jsonschema import validate

from oeh_policy.task_tree import TaskTree, validate_config
from oeh_policy.task_tree_runtime import update_schema, query_schema


SOURCE = {"call_id": "main-1", "observation_id": "image-1", "sim_time_s": 1., "request_id": "r"}


def goal(text="one task", leaf=None):
    return {"subgoal": text, "is_leaf": leaf, "achievement_condition": "visible result" if leaf else None,
            "required_evidence": ["current vision"] if leaf else [], "spec_refs": []}


def tree(tmp_path, **kwargs):
    kwargs.setdefault("start_time_s", 0.)
    return TaskTree(tmp_path, episode_id="episode", instruction="original task", **kwargs)


def update(t, *ops, update_id=None):
    value = {"update_id": update_id or f"u-{t.revision}", "expected_revision": t.revision, "operations": list(ops)}
    validate(value, update_schema())
    return t.update(value, source={**SOURCE, "sim_time_s": float(t.revision + 1)})


def split(*goals, node_id="current"):
    return {"operation": "decompose", "node_id": node_id, "children": list(goals)}


def prepare():
    return {"operation": "prepare", "node_id": "current", "achievement_condition": "visible result",
            "required_evidence": ["image/time sequence"]}


def complete():
    return {"operation": "complete", "node_id": "current", "reason": "result is visible",
            "evidence_refs": ["image-1"]}


def replan(levels=1, children=None):
    return {"operation": "replan", "node_id": "current", "levels": levels,
            "histories": [{"history": f"subtree process at level {i}", "reason": "occluded" if i == 0 else None}
                          for i in range(levels)], "children": children or []}


def nested(t):
    update(t, split(goal("A"), goal("B"), goal("C")),
           split(goal("a1"), goal("a2")), split(goal("x1", True), goal("x2", True)))
    return [q["node_ids"].copy() for q in t.state["queues"][1:]]


def test_current_only_decomposition_and_depth_are_atomic(tmp_path):
    t = tree(tmp_path, max_depth=2)
    update(t, split(goal("A"), goal("B")), split(goal("a1", True)))
    assert t.state["nodes"]["task-2"]["children"] == []
    before = t.path.read_bytes()
    for op in [split(goal(), node_id="task-2"), split(goal())]:
        with pytest.raises(ValueError):
            update(t, op)
        assert t.path.read_bytes() == before
    assert t.context()["partial_tree"][0][0]["subgoal"] == "original task"
    assert t.context()["partial_tree"][-1][0]["queue_position"] == 1
    assert t.context()["partial_tree"][-1][0]["depth"] == 2


def test_single_completion_pop_and_structural_ancestor_unwind(tmp_path):
    t = tree(tmp_path)
    ids = nested(t)
    update(t, complete())
    assert t.current_id == ids[2][1]
    assert t.state["nodes"][ids[2][0]]["status"] == "achieved"
    update(t, complete())
    assert t.current_id == ids[1][1]
    assert len(t.state["queues"]) == 3
    assert t.state["nodes"][ids[1][0]]["completion"]["judge"] == "structural_child_completion"
    update(t, prepare(), complete())
    assert t.current_id == ids[0][1]  # B, not A or root.
    assert t.state["nodes"][ids[0][0]]["status"] == "achieved"
    assert t.state["nodes"][ids[0][2]]["status"] == "not_started"


def test_two_explicit_completions_and_unprepared_complete_rejected(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal("a", True), goal("b", True)))
    before = copy.deepcopy(t.state)
    with pytest.raises(ValueError, match="one explicit|previous leaf"):
        update(t, complete(), complete())
    assert t.state == before
    u = tree(tmp_path / "other")
    with pytest.raises(ValueError, match="prepared"):
        update(u, complete())


def test_replan_preserves_old_nodes_and_appends_one_history_per_destroyed_queue(tmp_path):
    t = tree(tmp_path)
    ids = nested(t)
    update(t, complete())  # x1 has already left its queue, but remains in the tree.
    old = copy.deepcopy(t.state["nodes"])
    update(t, replan(2, [goal("new a", True)]))
    for nid, node in old.items():
        assert t.state["nodes"][nid]["subgoal"] == node["subgoal"]
        assert t.state["nodes"][nid]["status"] == node["status"]
        assert t.state["nodes"][nid]["is_leaf"] == node["is_leaf"]
        assert t.state["nodes"][nid]["children"][:len(node["children"])] == node["children"]
    assert t.state["nodes"][ids[2][0]]["status"] == "achieved"
    rp = [n for n in t.state["nodes"].values() if n.get("event_type") == "failed_replan"]
    assert len(rp) == 2
    assert [n["parent_id"] for n in rp] == [ids[1][0], ids[0][0]]
    assert rp[0]["reason"] == "occluded" and rp[1]["reason"] is None
    assert all(n["subgoal"] and n["status"] == "failed_replan" for n in rp)
    assert t.state["nodes"][ids[1][0]]["children"][-1] == rp[0]["node_id"]
    assert t.state["nodes"][ids[0][0]]["children"][-2] == rp[1]["node_id"]
    assert t.state["nodes"][t.current_id]["subgoal"] == "new a"
    assert len(t.state["queues"]) == 3
    assert ids[0][1:] == t.state["queues"][1]["node_ids"][1:]
    assert t.state["nodes"][ids[1][0]]["status"] == "in_progress"  # never false success.
    assert ids[1][0] not in {nid for q in t.state["queues"] for nid in q["node_ids"]}


def test_clear_does_not_complete_and_root_can_be_replanned(tmp_path):
    t = tree(tmp_path)
    nested(t)
    update(t, replan(3))
    assert t.current_id == "task-0" and t.state["queues"] == [{"parent_id": None, "depth": 0, "node_ids": ["task-0"], "plan_node_ids": ["task-0"]}]
    assert t.state["nodes"]["task-0"]["status"] == "in_progress"
    assert t.state["instruction"] == "original task"
    update(t, split(goal("new route", True)))
    assert t.state["nodes"][t.current_id]["subgoal"] == "new route"
    assert len([n for n in t.state["nodes"].values() if n.get("event_type") == "failed_replan"]) == 3


@pytest.mark.parametrize("bad", ["missing_history", "missing_reason", "too_many_levels"])
def test_replan_failure_never_loses_queue_or_history(tmp_path, bad):
    t = tree(tmp_path)
    nested(t)
    op = replan(2)
    if bad == "missing_history": op["histories"].pop()
    elif bad == "missing_reason": op["histories"][0]["reason"] = None
    else: op["levels"] = 10
    before = t.path.read_bytes()
    with pytest.raises(ValueError): update(t, op)
    assert t.path.read_bytes() == before


def test_four_queries_are_exact_and_include_history_siblings(tmp_path):
    t = tree(tmp_path)
    ids = nested(t)
    update(t, replan(1))
    rp = t.state["nodes"][ids[1][0]]["children"][-1]
    def query(mode, nid):
        validate({"kind": "task_tree_query", "operation": mode, "node_id": nid}, query_schema())
        return [n["node_id"] for n in t.query(mode, nid)["nodes"]]
    assert query("chain", ids[2][0]) == ["task-0", ids[0][0], ids[1][0], ids[2][0]]
    assert query("chain-span", ids[2][0]) == ["task-0", *ids[0], *ids[1], *ids[2], rp]
    assert query("children", ids[1][0]) == [*ids[2], rp]
    assert query("subtree", ids[1][0]) == [ids[1][0], *ids[2], rp]
    assert query("children", rp) == []
    with pytest.raises(ValueError, match="unknown"): query("subtree", "missing")


def test_checkpoint_full_recovery_idempotency_and_stale_revision(tmp_path):
    t = tree(tmp_path, task_spec={"id": "public"})
    value = {"update_id": "one", "expected_revision": 0, "operations": [split(goal("A", True))]}
    first = t.update(value, source=SOURCE)
    update(t, replan(1, [goal("B", True)]))
    restored = tree(tmp_path, task_spec={"id": "public"})
    assert restored.context(full=True) == t.context(full=True)
    assert restored.update(value, source=SOURCE) == first
    assert restored.revision == 2
    with pytest.raises(ValueError, match="reused"):
        restored.update({**value, "operations": [prepare()]}, source=SOURCE)
    with pytest.raises(ValueError, match="stale"):
        restored.update({**value, "update_id": "late"}, source=SOURCE)
    with pytest.raises(ValueError, match="identity"):
        tree(tmp_path, task_spec=None)
    saved = json.loads(t.path.read_text())
    saved["nodes"]["task-0"]["children"].append("task-0")
    t.path.write_text(json.dumps(saved))
    with pytest.raises(ValueError): tree(tmp_path, task_spec={"id": "public"})


def test_binding_prepared_final_leaf_and_attempt_never_counts_completion(tmp_path):
    t = tree(tmp_path)
    with pytest.raises(ValueError, match="prepare"):
        t.check_binding({"node_id": "task-0", "revision": 0})
    update(t, split(goal("A", True), goal("B", True)))
    binding = {"node_id": t.current_id, "revision": t.revision}
    for bad in [{**binding, "revision": 0}, {**binding, "node_id": "task-2"}]:
        with pytest.raises(ValueError, match="binding"): t.check_binding(bad)
    t.record_attempt("attempt", binding, source=SOURCE, action={"mode": "student"})
    assert t.state["attempts"]["attempt"]["status"] == "result_unknown"
    t.record_result("attempt", {"executed_steps": 1})
    assert t.current_id == binding["node_id"] and t.state["nodes"][t.current_id]["status"] == "in_progress"
    with pytest.raises(ValueError, match="already submitted"):
        t.record_attempt("attempt", binding, source=SOURCE, action={})
    assert tree(tmp_path).state["attempts"] == t.state["attempts"]


def test_failed_disk_commit_keeps_in_memory_state(tmp_path, monkeypatch):
    t = tree(tmp_path)
    before = copy.deepcopy(t.state)
    from pathlib import Path
    monkeypatch.setattr(Path, "replace", lambda *args: (_ for _ in ()).throw(OSError("disk unavailable")))
    with pytest.raises(OSError): update(t, prepare())
    assert t.state == before


def test_task_tree_config_is_independent_of_press_and_rejects_old_options():
    cfg = {"mode": "review-stmem", "semmem": {"policy": "task-tree"}}
    assert validate_config(cfg) == {"policy": "hierarchical-policy", "max_depth": 5}
    for value in [0, True, -1, 2.5]:
        with pytest.raises(ValueError): validate_config({**cfg, "semmem": {"policy": "task-tree", "max_depth": value}})
    with pytest.raises(ValueError): validate_config({**cfg, "semmem": {"policy": "task-tree", "enforce_guard": True}})


def test_initial_queue_contains_instruction_and_root_completion_pops_it(tmp_path):
    t = tree(tmp_path)
    assert t.state['queues'] == [{'parent_id': None, 'depth': 0, 'node_ids': ['task-0'], 'plan_node_ids': ['task-0']}]
    context = t.context()
    assert [[n['subgoal'] for n in row] for row in context['partial_tree']] == [['original task']]
    assert context['current_node_id'] == 'task-0'
    assert context['current_node'] == 'original task'
    assert 'TaskQueues' not in context and 'TaskTree' not in context
    update(t, prepare(), complete())
    assert t.state['queues'] == [] and t.current_id is None
    assert t.context()['current_node'] is None
    assert t.context()['partial_tree'][0][0]['status'] == 'achieved'
    assert tree(tmp_path).context(full=True) == t.context(full=True)


def test_partial_tree_ancestors_are_singletons_current_siblings_include_completed_and_replan(tmp_path):
    t = tree(tmp_path)
    update(t, split(goal('A'), goal('B')), split(goal('phase 1'), goal('phase 2')),
           split(*(goal('step ' + letter, True) for letter in 'ABCDEF')))
    update(t, complete())
    update(t, complete())
    context = t.context()
    rows = [[n['subgoal'] for n in row] for row in context['partial_tree']]
    assert rows == [['original task'], ['A'], ['phase 1'], ['step ' + c for c in 'ABCDEF']]
    assert context['current_node'] == 'step C'
    current = context['partial_tree'][-1][2]
    assert current['is_current'] and current['queue_position'] == 1
    assert all(n['status'] == 'achieved' and n['queue_position'] is None for n in context['partial_tree'][-1][:2])
    assert sum(n['is_current'] for row in context['partial_tree'] for n in row) == 1
    update(t, replan(1, [goal('new step', True)]))
    context = t.context()
    assert [len(row) for row in context['partial_tree']] == [1, 1, 1, 8]
    assert context['partial_tree'][-1][-2]['event_type'] == 'failed_replan'
    assert context['partial_tree'][-1][-2]['status'] == 'failed_replan'
    assert context['partial_tree'][-1][-1]['is_current']
    assert all(n['queue_position'] is None for n in context['partial_tree'][-1][:-1])
    span = t.query('chain-span', t.current_id)
    assert {'B', 'phase 2'} <= {n.get('subgoal') for n in span['nodes']}
    assert 'TaskQueues' not in span


def test_root_queue_cannot_be_destroyed_and_update_ack_does_not_repeat_context(tmp_path):
    t = tree(tmp_path)
    result = update(t, split(goal('child', True)))
    assert set(result) == {'status', 'update_id', 'revision', 'current_node_id'}
    before = copy.deepcopy(t.state)
    with pytest.raises(ValueError, match='depth-0'):
        update(t, replan(2))
    assert t.state == before
    full = t.context(full=True)
    assert [[n["node_id"] for n in row] for row in full["TaskQueues"]] == [["task-0"], [t.current_id]]
    assert {n["node_id"] for row in full["TaskQueues"] for n in row} <= {n["node_id"] for row in full["TaskTree"] for n in row}


def test_removed_task_native_policy_and_previous_checkpoint_schema_rejected(tmp_path):
    for value in [None, True, 'naive-policy', {}, {'policy': 'naive-policy'}]:
        with pytest.raises(ValueError): validate_config({'mode':'review-stmem','semmem':value})
    t = tree(tmp_path)
    data = copy.deepcopy(t.state)
    data['schema'] = 'oeh.semmem.task-tree.v1'
    t.path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='schema'):
        tree(tmp_path)
