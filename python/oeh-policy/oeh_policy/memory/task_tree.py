"""Subgoal plans and immutable event history; no perception or model calls."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path


from .event_tree_time import TIME_DOMAIN, seconds, source_time, interval, begin, finish, leaf_history


SCHEMA = "oeh.semmem.event-tree.v6"
LEGACY_EVENT_SCHEMA = "oeh.semmem.event-tree.v4"
LEGACY_SCHEMA = "oeh.semmem.task-tree.v3"
STATUSES = {"not_started", "in_progress", "achieved"}


def policy_name(value):
    name = (value or {}).get("policy") if isinstance(value, dict) else None
    return "hierarchical-policy" if name == "task-tree" else name


def validate_config(cfg):
    given = cfg["semmem"]
    name = policy_name(given)
    allowed = {"policy", "max_depth"} if name == "hierarchical-policy" else {"policy"}
    if (not isinstance(given, dict) or name not in {"base-policy", "hierarchical-policy"}
            or cfg.get("mode") not in {"review-stmem", "planner"} or set(given) - allowed):
        raise ValueError("SemMem supports base-policy or hierarchical-policy in review-stmem")
    if name == "base-policy":
        return {"policy": name}
    depth = given.get("max_depth", 5)
    if type(depth) is not int or depth < 1:
        raise ValueError("hierarchical max_depth must be a positive benchmark hyperparameter")
    return {"policy": name, "max_depth": depth}


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"nonempty {name} required")
    return value


def _strings(value, name, *, nonempty=False):
    if not isinstance(value, list) or nonempty and not value:
        raise ValueError(f"{name} must be a {'nonempty ' if nonempty else ''}list")
    for item in value:
        _text(item, name)
    return copy.deepcopy(value)


def _fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= set(value) or set(value) - set(required) - set(optional):
        raise ValueError("invalid fields; required: " + ", ".join(required))


class EventTree:
    """Single runtime writer; atomic checkpoints include request deduplication and attempts."""

    def __init__(self, directory, *, episode_id, instruction, task_spec=None, max_depth=5, start_time_s=None, migration_provenance=None, start_native_step=None):
        self.path = Path(directory) / "task-tree.json"
        if type(max_depth) is not int or max_depth < 1:
            raise ValueError("invalid max_depth")
        _text(instruction, "instruction")
        self.state = {"schema": SCHEMA, "episode_id": episode_id, "instruction": instruction,
                      "task_spec": copy.deepcopy(task_spec), "max_depth": max_depth, "revision": 0,
                      "root_id": "task-0", "next_id": 1, "nodes": {},
                      "queues": [{"parent_id": None, "depth": 0, "node_ids": ["task-0"], "plan_node_ids": ["task-0"]}],
                      "updates": {}, "attempts": {}, "last_departure_time": None, "event_queue": [],
                      "time_domain": TIME_DOMAIN, "last_time_s": seconds(start_time_s), "episode_closed": False}
        self.state["nodes"]["task-0"] = self._task("task-0", None, 0, 1, {
            "subgoal": instruction, "is_leaf": None, "achievement_condition": None,
            "required_evidence": [], "spec_refs": []})
        self.state["nodes"]["task-0"]["status"] = "in_progress"
        begin(self.state["nodes"]["task-0"], start_time_s)
        self.state["current_leaf_entry"] = self._entry("task-0", start_time_s, start_native_step)
        self.state["nodes"]["task-0"]["source"] = {"kind": "instruction", "episode_id": episode_id}
        self._availability = {"status": "available"}
        self.restored = self.path.exists()
        if self.restored:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            original_schema = saved.get("schema")
            if saved.get("schema") == LEGACY_SCHEMA:
                saved = self._upgrade_v3(saved)
            if saved.get("schema") in {LEGACY_EVENT_SCHEMA, "oeh.semmem.event-tree.v5"}:
                from .memory_migration import upgrade_tree
                saved = upgrade_tree(saved, migration_provenance)
                saved["migration"]["source_schema"] = original_schema
            for key in ("schema", "episode_id", "instruction", "task_spec", "max_depth"):
                if saved.get(key) != self.state[key]:
                    raise ValueError("task-tree checkpoint identity mismatch: " + key)
            self.state = saved
            self._check()
            self._snapshot = copy.deepcopy(self.state)
        else:
            self._commit(self.state)

    @staticmethod
    def _entry(node_id, at, step):
        return {"node_id": node_id, "sim_time_s": seconds(at),
                "native_step": step if type(step) is int and step >= 0 else None} if node_id else None

    @staticmethod
    def _upgrade_v3(saved):
        """In-memory migration; retain IDs, provenance, prior results and deduplication records.

        Loading alone does not rewrite the old checkpoint; the next authorized update saves the current schema.
        """
        saved = copy.deepcopy(saved)
        saved["schema"] = LEGACY_EVENT_SCHEMA
        saved["event_queue"] = []
        for nid in sorted(saved["nodes"], key=lambda value: int(value.split("-")[-1])):
            node = saved["nodes"][nid]
            if node["kind"] == "task":
                node["kind"] = "subgoal"
            elif node["kind"] == "replan":
                node.update(kind="event", event_type="failed_replan", is_leaf=True)
                saved["event_queue"].append(nid)
        return saved

    @staticmethod
    def _task(nid, parent, depth, ordinal, spec):
        _fields(spec, ("subgoal", "is_leaf", "achievement_condition", "required_evidence", "spec_refs"))
        _text(spec["subgoal"], "subgoal")
        if spec["is_leaf"] is not None and type(spec["is_leaf"]) is not bool:
            raise ValueError("is_leaf must be boolean or null")
        if spec["achievement_condition"] is not None:
            _text(spec["achievement_condition"], "achievement_condition")
        _strings(spec["required_evidence"], "required_evidence")
        _strings(spec["spec_refs"], "spec_refs")
        if spec["is_leaf"] is True and not spec["achievement_condition"]:
            raise ValueError("an executable leaf needs an achievement condition")
        return {"node_id": nid, "kind": "subgoal", "parent_id": parent, "depth": depth,
                "ordinal": ordinal, **interval(), **copy.deepcopy(spec), "status": "not_started", "children": [], "child_count": 0, "attempt_ids": []}

    @property
    def revision(self):
        return self.state["revision"]

    @property
    def current_id(self):
        if self.state["queues"]:
            return self.state["queues"][-1]["node_ids"][0]
        return None

    def context(self, *, full=False, include_partial=True):
        """Ancestors as singletons, current-level siblings complete; queues only on recovery."""
        nodes = self.state["nodes"]
        current = self.current_id
        # Finished tasks have no live node; keep the original instruction visible.
        chain, nid = [], current or self.state["root_id"]
        while nid is not None:
            chain.append(nid)
            nid = nodes[nid]["parent_id"]
        chain.reverse()
        rows = [[nid] for nid in chain[:-1]]
        parent = nodes[chain[-1]]["parent_id"]
        rows.append(list(nodes[parent]["children"]) if parent else [chain[-1]])
        positions = {nid: i + 1 for queue in self.state["queues"] for i, nid in enumerate(queue["node_ids"])}
        def project(nid):
            fields = ("node_id", "kind", "parent_id", "depth", "ordinal", "child_count", "subgoal",
                      "is_leaf", "achievement_condition", "required_evidence", "spec_refs", "status",
                      "failed_node_id", "history", "reason", "event_type", "summary",
                      "completed_node_id", "condition_status", "repair_node_id", "resume_node_id", "repair_role",
                      "counterevidence_event_id", "start_time_s", "end_time_s", "interval_state")
            node = {k: copy.deepcopy(nodes[nid][k]) for k in fields if k in nodes[nid]}
            node["queue_position"] = positions.get(nid)
            node["is_current"] = nid == current
            return node
        result = {"schema": SCHEMA, "episode_id": self.state["episode_id"], "revision": self.revision,
                  "root_id": self.state["root_id"], "max_depth": self.state["max_depth"], "time_domain": TIME_DOMAIN,
                  "current_node": nodes[current]["subgoal"] if current else None,
                  "current_node_id": current}
        result["current_task"] = project(current) if current else None
        result["last_departure_time"] = self.state["last_departure_time"]
        if include_partial or full:
            result["partial_tree"] = [[project(nid) for nid in row] for row in rows]
            result["EventQueue"] = self.model_event_queue()
        if full:
            result["TaskTree"] = self.model_tree_rows()
            result["TaskQueues"] = self.model_queue_rows()
        return result

    def model_node(self, nid):
        """Public planning view. Sources and per-action audits remain invisible in checkpoints."""
        raw = self.state["nodes"][nid]
        fields = ("node_id", "kind", "parent_id", "depth", "ordinal", "child_count", "children",
                  "subgoal", "is_leaf", "achievement_condition", "required_evidence", "spec_refs",
                  "status", "failed_node_id", "history", "reason", "event_type", "summary",
                  "completed_node_id", "condition_status", "repair_node_id", "resume_node_id", "repair_role",
                  "counterevidence_event_id", "evidence", "start_time_s", "end_time_s", "interval_state")
        node = {k: copy.deepcopy(raw[k]) for k in fields if k in raw}
        for key, allowed in {
            "completion": ("judge", "verified", "evidence_refs", "reason", "required_children", "evidence", "failed_replan_ids"),
            "departure": ("outcome", "evidence_provided_at", "evidence_refs", "evidence_valid")}.items():
            if key in raw:
                node[key] = {k: copy.deepcopy(raw[key][k]) for k in allowed if k in raw[key]}
        return node

    def model_tree_rows(self):
        rows, pending = [], [self.state["root_id"]]
        while pending:
            rows.append([self.model_node(nid) for nid in pending])
            pending = [child for nid in pending for child in self.state["nodes"][nid]["children"]]
        return rows

    def model_queue_rows(self):
        return [[self.model_node(nid) for nid in q["node_ids"]] for q in self.state["queues"]]

    def model_event_queue(self):
        """One append-only observation/history queue, never an executable task queue."""
        return [self.model_node(nid) for nid in self.state["event_queue"]]

    def tree_rows(self):
        rows, pending = [], [self.state["root_id"]]
        while pending:
            rows.append([copy.deepcopy(self.state["nodes"][nid]) for nid in pending])
            pending = [child for nid in pending for child in self.state["nodes"][nid]["children"]]
        return rows

    def queue_rows(self):
        return [[copy.deepcopy(self.state["nodes"][nid]) for nid in queue["node_ids"]]
                for queue in self.state["queues"]]

    def read_snapshot(self):
        """Committed domain state, not a refreshed Context/model projection."""
        return {"status": "ok", "snapshot": copy.deepcopy(self._snapshot),
                "availability": copy.deepcopy(self._availability)}

    def _commit(self, state):
        # A failed checkpoint keeps the published snapshot. File side effects may
        # already exist, so availability never implies a durable rollback.
        write_started = False
        try:
            snapshot = copy.deepcopy(state)
            if self.path.exists():
                raw = self.path.read_bytes()
                old_schema = json.loads(raw).get("schema")
                if old_schema != SCHEMA:
                    archive = self.path.with_name("task-tree.legacy-" + old_schema.rsplit(".", 1)[-1] + ".json")
                    if not archive.exists():
                        with archive.open("xb") as stream:
                            write_started = True
                            stream.write(raw)
            previous = self.state.get("event_queue", [])
            if state["event_queue"][:len(previous)] != previous:
                raise ValueError("event history cannot be removed or reordered")
            if any(state["nodes"].get(nid) != self.state["nodes"][nid] for nid in previous):
                raise ValueError("event nodes are immutable")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pending = self.path.with_suffix(".tmp")
            try:
                with pending.open("w", encoding="utf-8") as stream:
                    write_started = True
                    json.dump(state, stream, ensure_ascii=False, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(self.path)
            finally:
                pending.unlink(missing_ok=True)
            self.state = state
            self._snapshot = snapshot
        except Exception as exc:
            self._availability = {"status": "write_failed", "error_type": type(exc).__name__,
                                  "commit_status": "unknown" if write_started else "not_committed"}
            raise
        self._availability = {"status": "available"}

    def _id(self):
        nid = "task-" + str(self.state["next_id"])
        self.state["next_id"] += 1
        return nid

    def _expand(self, children, source):
        parent = self.state["nodes"][self.current_id]
        if not isinstance(children, list) or not children:
            raise ValueError("decompose requires nonempty children")
        depth = parent["depth"] + 1
        if depth > self.state["max_depth"]:
            raise ValueError("max_depth exceeded")
        ids = []
        for spec in children:
            nid = self._id()
            node = self._task(nid, parent["node_id"], depth, len(parent["children"]) + 1, spec)
            node["source"] = copy.deepcopy(source)
            self.state["nodes"][nid] = node
            parent["children"].append(nid)
            parent["child_count"] = len(parent["children"])
            ids.append(nid)
        parent["is_leaf"] = False
        self.state["nodes"][ids[0]]["status"] = "in_progress"
        begin(self.state["nodes"][ids[0]], source_time(source))
        self.state["queues"].append({"parent_id": parent["node_id"], "depth": depth, "node_ids": ids, "plan_node_ids": list(ids)})

    def _evidence_time(self, source, node, refs=(), claim_time=None):
        timestamp = source.get("evidence_time", source.get("sim_time_s")) if refs else source.get("sim_time_s")
        times = source.get("evidence_reference_times", {})
        if refs and refs[0] in times:
            timestamp = times[refs[0]]
        if claim_time is not None:
            if refs and claim_time != timestamp:
                raise ValueError('cited time must match its original observation')
            timestamp = claim_time
        start, end = node["start_time_s"], source_time(source)
        if (seconds(timestamp) is None or start is None or end is None
                or not start <= timestamp <= end):
            raise ValueError("evidence time must lie in the node's closed [start, end] interval")
        return timestamp

    def _depart(self, source, outcome, evidence_refs=(), claim_time=None):
        node = self.state["nodes"][self.current_id]
        if evidence_refs and source.get("evidence_owner", self.current_id) != self.current_id:
            raise ValueError("evidence belongs to the previous leaf; observe the new current leaf first")
        refs = _strings(list(evidence_refs), "evidence_refs")
        if len(refs) > 1:
            raise ValueError("only one current evidence reference may be cited")
        if refs and "available_evidence_refs" in source and refs[0] not in source["available_evidence_refs"]:
            raise ValueError("evidence reference is not in the supplied STMem evidence slot")
        timestamp = self._evidence_time(source, node, evidence_refs, claim_time)
        last = self.state["last_departure_time"]
        if last is not None and timestamp <= last:
            raise ValueError("leaf evidence time conflict: departures must strictly increase")
        node["departure"] = {"outcome": outcome, "evidence_provided_at": timestamp,
                             "evidence_refs": refs, "evidence_valid": False, "source": copy.deepcopy(source)}
        self.state["last_departure_time"] = timestamp
        finish(node, source_time(source))

    def _complete(self, operation, source):
        node = self.state["nodes"][self.current_id]
        if node["is_leaf"] is not True:
            raise ValueError("only a prepared current leaf may be completed")
        evidence = _strings(operation["evidence_refs"], "evidence_refs")
        self._depart(source, "achieved", evidence, operation.get('time_s'))
        reason = _text(operation["reason"], "completion reason")
        record = {"judge": "primary_llm", "verified": False, "evidence_refs": evidence,
                  "reason": reason, "source": copy.deepcopy(source)}
        node["status"], node["completion"] = "achieved", record
        while self.state["queues"]:
            queue = self.state["queues"][-1]
            queue["node_ids"].pop(0)
            if queue["node_ids"]:
                self.state["nodes"][queue["node_ids"][0]]["status"] = "in_progress"
                begin(self.state["nodes"][queue["node_ids"][0]], source_time(source))
                break
            self.state["queues"].pop()
            if queue["parent_id"] is None:
                break  # The instruction itself has left depth-0's queue.
            parent = self.state["nodes"][queue["parent_id"]]
            parent["status"] = "achieved"
            finish(parent, source_time(source))
            parent["completion"] = {"judge": "structural_child_completion", "verified": False,
                                     "source": copy.deepcopy(source), "required_children": list(queue["plan_node_ids"]),
                                     "evidence": {"kind": "all_required_children_achieved", "last_leaf_time": self.state["last_departure_time"]},
                                     "failed_replan_ids": list(dict.fromkeys(
                                         [nid for nid in parent["children"] if self.state["nodes"][nid].get("event_type") == "failed_replan"] +
                                         [rid for nid in queue["plan_node_ids"] for rid in self.state["nodes"][nid].get("completion", {}).get("failed_replan_ids", [])]))}

    def _replan(self, operation, source):
        levels, histories = operation["levels"], operation["histories"]
        if type(levels) is not int or not 1 <= levels < len(self.state["queues"]):
            raise ValueError("replan levels must select existing bottom queues and preserve depth-0 instruction")
        if not isinstance(histories, list) or len(histories) != levels:
            raise ValueError("one history per destroyed queue, deepest first, required")
        departing_leaf = self.current_id
        self._depart(source, "failed_replan")
        for i, history in enumerate(histories):
            _fields(history, ("history", "reason"))
            _text(history["history"], "subtree history")
            if i == 0 or history["reason"] is not None:
                _text(history["reason"], "replan reason")
            queue = self.state["queues"].pop()
            retired = list(queue["node_ids"])
            while retired:
                old = self.state["nodes"][retired.pop()]
                if old["kind"] == "subgoal":
                    finish(old, source_time(source))
                    retired.extend(old["children"])
            parent = self.state["nodes"][queue["parent_id"]]
            nid = self._id()
            failed = self.state["nodes"][queue["node_ids"][0]]
            self.state["nodes"][nid] = {"node_id": nid, "kind": "event", "event_type": "failed_replan", "is_leaf": True, "parent_id": parent["node_id"],
                "depth": queue["depth"], "ordinal": len(parent["children"]) + 1,
                "subgoal": failed["subgoal"], **interval(source_time(source), source_time(source), "closed"), "status": "failed_replan", "failed_node_id": failed["node_id"],
                "children": [], "child_count": 0, "history": history["history"], "reason": history["reason"],
                "evidence": {"kind": "leaf_failed_replan" if i == 0 else "subtree_failed_replan",
                             "leaf_node_id": departing_leaf, "provided_at": self.state["last_departure_time"]},
                "source": copy.deepcopy(source), "removed_queue": copy.deepcopy(queue["node_ids"])}
            self.state["event_queue"].append(nid)
            parent["children"].append(nid)
            parent["child_count"] = len(parent["children"])
            failed["failure"] = {"replan_node_id": nid, "leaf_node_id": departing_leaf,
                                 "evidence_provided_at": self.state["last_departure_time"]}
        self.state["nodes"][self.current_id]["is_leaf"] = None
        if operation["children"]:
            self._expand(operation["children"], source)
        elif not isinstance(operation["children"], list):
            raise ValueError("replacement children must be a list; [] clears without completing")

    def _record_event(self, operation, source):
        parent = self.state["nodes"][self.current_id]
        refs = _strings(operation["evidence_refs"], "evidence_refs")
        if len(refs) > 1 or (refs and refs[0] not in source.get("available_evidence_refs", [])):
            raise ValueError("event accepts at most one exact currently supplied evidence reference")
        if refs and source.get("evidence_owner") != self.current_id:
            raise ValueError("event evidence belongs to the previous subgoal")
        observed = seconds(operation.get("time_s") if operation.get("time_s") is not None else
                           source.get("observation_time_s", source.get("evidence_time", source.get("sim_time_s"))))
        delivered = source_time(source)
        if observed is not None and delivered is not None and observed > delivered:
            raise ValueError("observation time cannot be in the future of its packet")
        evidence_source = {**source, "evidence_time": observed}
        # An uncited history claim needs a valid time, not a mandatory evidence
        # attachment. It is never an independently verified success assertion.
        timestamp = self._evidence_time(evidence_source, parent, refs) if refs else observed
        if timestamp is None or parent['start_time_s'] is None or delivered is None or not parent['start_time_s'] <= timestamp <= delivered:
            raise ValueError("event time must lie in the node's closed [start, end] interval")
        if refs and operation.get('time_s') is not None and operation['time_s'] != timestamp:
            raise ValueError("cited event time must match its original observation")
        observed = timestamp
        nid = self._id()
        self.state["nodes"][nid] = {
            "node_id": nid, "kind": "event", "event_type": "scene_observation", "is_leaf": True,
            "parent_id": self.current_id, "depth": parent["depth"] + 1,
            "ordinal": len(parent["children"]) + 1, "children": [], "child_count": 0,
            "status": "recorded", **interval(observed, observed, "closed"), "summary": _text(operation["summary"], "event summary"),
            "evidence": {"kind": "primary_llm_observation_claim", "verified": False,
                         "provided_at": timestamp, "observation_id": source.get("observation_id"),
                         "evidence_refs": refs}, "source": copy.deepcopy(source)}
        parent["children"].append(nid)
        parent["child_count"] = len(parent["children"])
        self.state["event_queue"].append(nid)

    def _counterevidence(self, operation, source):
        """Record a later model claim and plan repair; never retract historical completion."""
        target = self.state["nodes"].get(_text(operation["completed_node_id"], "completed_node_id"))
        if not target or target.get("kind") != "subgoal" or target.get("status") != "achieved" or not target.get("completion"):
            raise ValueError("counterevidence requires an existing achieved task with a completion claim")
        if operation["condition_status"] not in {"contradicted", "no_longer_supported"}:
            raise ValueError("unknown counterevidence condition_status")
        # Reuse ordinary history-claim evidence/time ownership checks, including optional citations.
        self._record_event(operation, source)
        event_id = self.state["event_queue"][-1]
        self._expand([operation["repair"], operation["resume"]], source)
        repair = self.state["nodes"][self.current_id]
        resume = self.state["nodes"][self.state["queues"][-1]["node_ids"][1]]
        for node, role in ((repair, "repair"), (resume, "resume")):
            node.update(completed_node_id=target["node_id"], counterevidence_event_id=event_id, repair_role=role)
        event = self.state["nodes"][event_id]
        event.update(event_type="counterevidence", completed_node_id=target["node_id"],
                     condition_status=operation["condition_status"], repair_node_id=repair["node_id"], resume_node_id=resume["node_id"])
        event["evidence"]["kind"] = "primary_llm_counterevidence_claim"

    def update(self, value, *, source):
        if self.state["episode_closed"]:
            raise ValueError("episode is closed")
        _fields(value, ("update_id", "expected_revision", "operations"))
        _text(value["update_id"], "update_id")
        fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        cached = self.state["updates"].get(value["update_id"])
        if cached is not None:
            if cached["fingerprint"] != fingerprint:
                raise ValueError("update_id reused with different content")
            return copy.deepcopy(cached["result"])
        if type(value["expected_revision"]) is not int or value["expected_revision"] != self.revision:
            raise ValueError("stale task-tree revision")
        operations = value["operations"]
        if not isinstance(operations, list) or not operations:
            raise ValueError("nonempty operations required")
        # Local validation/atomic mutation only; no rollout of future branches.
        draft = copy.copy(self)
        draft.state = copy.deepcopy(self.state)
        at = source_time(source)
        if at is not None:
            if draft.state["last_time_s"] is not None and at < draft.state["last_time_s"]:
                raise ValueError("simulation time cannot move backwards")
            draft.state["last_time_s"] = at
        completes = 0
        source = copy.deepcopy(source)
        source.setdefault("evidence_owner", self.current_id)
        for op in operations:
            if not isinstance(op, dict):
                raise ValueError("task operation must be an object")
            kind = op.get("operation")
            if draft.current_id is None:
                raise ValueError("task already reported achieved")
            _text(op.get("node_id"), "node_id")
            if op["node_id"] not in ("current", draft.current_id):
                raise ValueError("only the current queue head may be changed")
            if kind == "record_event":
                _fields(op, ("operation", "node_id", "summary", "evidence_refs"), ("time_s",))
                draft._record_event(op, source)
            elif kind == "replan":
                _fields(op, ("operation", "node_id", "levels", "histories", "children"))
                draft._replan(op, source)
            elif kind == "counterevidence":
                _fields(op, ("operation", "node_id", "completed_node_id", "condition_status", "summary", "evidence_refs", "repair", "resume"))
                draft._counterevidence(op, source)
            elif kind == "decompose":
                _fields(op, ("operation", "node_id", "children"))
                draft._expand(op["children"], source)
            elif kind == "prepare":
                _fields(op, ("operation", "node_id", "achievement_condition", "required_evidence"))
                node = draft.state["nodes"][draft.current_id]
                node["achievement_condition"] = _text(op["achievement_condition"], "achievement_condition")
                node["required_evidence"] = _strings(op["required_evidence"], "required_evidence")
                node["is_leaf"] = True
                node["preparation_source"] = copy.deepcopy(source)
            elif kind == "complete":
                _fields(op, ("operation", "node_id", "reason", "evidence_refs"), ("time_s",))
                completes += 1
                if completes > 1:
                    raise ValueError("only one explicit completion per response")
                draft._complete(op, source)
            else:
                raise ValueError("unknown task operation")
        # A return to an old ancestor starts a new current visit, not a new lifecycle.
        # Preparation/wording updates on the same node do not reset residence.
        if draft.current_id != self.current_id:
            draft.state["current_leaf_entry"] = self._entry(draft.current_id, at, source.get("native_step"))
        draft.state["revision"] += 1
        draft._check()
        result = {"status": "stored", "update_id": value["update_id"], "revision": draft.revision,
                  "current_node_id": draft.current_id}
        draft.state["updates"][value["update_id"]] = {"fingerprint": fingerprint, "result": copy.deepcopy(result)}
        self._commit(draft.state)
        return result

    def close_intervals(self, at=None):
        """Close only temporal lifetimes; no new completion/evidence or robot actions."""
        if self.state["episode_closed"]:
            return
        at = seconds(at)
        if at is not None and self.state["last_time_s"] is not None and at < self.state["last_time_s"]:
            raise ValueError("episode close time precedes recorded observations")
        state = copy.deepcopy(self.state)
        for node in state["nodes"].values():
            if node["kind"] == "subgoal":
                finish(node, at)
        state.update(episode_closed=True, episode_end_time_s=at, revision=self.revision + 1)
        if at is not None:
            state["last_time_s"] = at
        self._commit(state)

    def query(self, operation, node_id=None, **options):
        if operation == "leaf_history":
            if node_id is not None:
                raise ValueError("leaf_history uses node_id=null within this episode")
            if set(options) != {"tl", "tr", "offset", "limit"}:
                raise ValueError("leaf_history requires tl, tr, offset and limit")
            return leaf_history(self, **options)
        if options:
            raise ValueError("unexpected query options")
        if operation in {"full_tree", "all_queues", "queue", "event_queue"}:
            if node_id not in (None, self.current_id):
                raise ValueError("global/current queue query uses null or current node_id")
            result = {"schema": SCHEMA, "revision": self.revision, "operation": operation,
                      "current_node_id": self.current_id}
            if operation == "full_tree":
                result["TaskTree"] = self.model_tree_rows()
                result["EventQueue"] = self.model_event_queue()
            elif operation == "event_queue": result["EventQueue"] = self.model_event_queue()
            elif operation == "all_queues": result["TaskQueues"] = self.model_queue_rows()
            else: result["TaskQueue"] = self.model_queue_rows()[-1] if self.state["queues"] else []
            return result
        if node_id not in self.state["nodes"]:
            raise ValueError("unknown task node_id")
        nodes = self.state["nodes"]
        if operation == "children":
            ids = list(nodes[node_id].get("children", []))
        elif operation == "subtree":
            ids, pending = [], [node_id]
            while pending:
                nid = pending.pop()
                ids.append(nid)
                pending.extend(reversed(nodes[nid].get("children", [])))
        elif operation in ("chain", "chain-span"):
            chain, nid = [], node_id
            while nid is not None:
                chain.append(nid)
                nid = nodes[nid]["parent_id"]
            ids = []
            for nid in reversed(chain):
                parent = nodes[nid]["parent_id"]
                ids.extend(nodes[parent]["children"] if operation == "chain-span" and parent else [nid])
            ids = list(dict.fromkeys(ids))
        else:
            raise ValueError("query must be subtree, chain, chain-span or children")
        return {"schema": SCHEMA, "revision": self.revision, "operation": operation, "node_id": node_id,
                "nodes": [self.model_node(nid) for nid in ids],
                "current_node_id": self.current_id}

    def check_binding(self, binding):
        _fields(binding, ("node_id", "revision"))
        if type(binding["revision"]) is not int or binding["revision"] != self.revision or binding["node_id"] != self.current_id:
            raise ValueError("action binding does not match the final task-tree revision/current leaf")
        node = self.state["nodes"].get(self.current_id)
        if not node or node["is_leaf"] is not True or not node["achievement_condition"]:
            raise ValueError("prepare or decompose the current task before motion")

    def record_attempt(self, attempt_id, binding, *, source, action):
        if self.state["episode_closed"]:
            raise ValueError("episode is closed")
        self.check_binding(binding)
        if attempt_id in self.state["attempts"]:
            raise ValueError("task action attempt already submitted; inspect its actual result")
        state = copy.deepcopy(self.state)
        state["nodes"][binding["node_id"]]["attempt_ids"].append(attempt_id)
        state["attempts"][attempt_id] = {"binding": copy.deepcopy(binding), "source": copy.deepcopy(source),
            "action": copy.deepcopy(action), "status": "result_unknown"}
        self._commit(state)

    def record_result(self, attempt_id, result):
        state = copy.deepcopy(self.state)
        state["attempts"][attempt_id]["result"] = copy.deepcopy(result)
        state["attempts"][attempt_id]["status"] = "result_recorded"
        self._commit(state)

    def _check(self):
        state, nodes = self.state, self.state["nodes"]
        if state.get("time_domain") != TIME_DOMAIN:
            raise ValueError("unknown event-tree time domain")
        seconds(state.get("last_time_s"))
        entry = state.get("current_leaf_entry")
        if entry is not None:
            if (not isinstance(entry, dict) or set(entry) != {"node_id", "sim_time_s", "native_step"}
                    or entry["node_id"] != self.current_id
                    or entry["native_step"] is not None and (type(entry["native_step"]) is not int or entry["native_step"] < 0)):
                raise ValueError("invalid current leaf entry")
            seconds(entry["sim_time_s"])
        if type(state["revision"]) is not int or state["revision"] < 0:
            raise ValueError("invalid checkpoint revision")
        seen, pending = set(), [(state["root_id"], None, 0)]
        while pending:
            nid, parent, depth = pending.pop()
            if nid in seen or nid not in nodes:
                raise ValueError("invalid task-tree edges")
            seen.add(nid)
            node = nodes[nid]
            if node["node_id"] != nid or node["parent_id"] != parent or node["depth"] != depth or depth > state["max_depth"] + (node["kind"] == "event"):
                raise ValueError("invalid task-tree hierarchy")
            start, end = seconds(node["start_time_s"]), seconds(node["end_time_s"])
            if (node["interval_state"] not in {"pending", "open", "closed"}
                    or start is not None and end is not None and end < start
                    or node["interval_state"] in {"pending", "open"} and end is not None
                    or node["interval_state"] == "pending" and start is not None
                    or node["kind"] == "event" and (start != end or node["interval_state"] != "closed")):
                raise ValueError("invalid node time interval")
            if node.get("child_count") != len(node.get("children", [])):
                raise ValueError("invalid child_count")
            if node["kind"] == "subgoal":
                if node["status"] not in STATUSES:
                    raise ValueError("invalid task status")
                for i, child in enumerate(node["children"]):
                    if nodes[child]["ordinal"] != i + 1:
                        raise ValueError("invalid task-tree order")
                    pending.append((child, nid, depth + 1))
            elif (node["kind"] != "event" or node.get("is_leaf") is not True or node["child_count"]
                  or node.get("event_type") not in {"scene_observation", "failed_replan", "counterevidence"}
                  or not isinstance(node.get("source"), dict) or not isinstance(node.get("evidence"), dict)):
                raise ValueError("invalid immutable event leaf")
            elif node["event_type"] == "failed_replan":
                if not node.get("subgoal") or node.get("status") != "failed_replan":
                    raise ValueError("invalid failed replan event")
            elif not node.get("summary") or node.get("status") != "recorded":
                raise ValueError("invalid scene observation event")
            if node.get("event_type") == "counterevidence":
                target = nodes.get(node.get("completed_node_id"), {})
                repair = nodes.get(node.get("repair_node_id"), {})
                resume = nodes.get(node.get("resume_node_id"), {})
                if (target.get("status") != "achieved" or not target.get("completion")
                        or node.get("condition_status") not in {"contradicted", "no_longer_supported"}
                        or repair.get("kind") != "subgoal" or repair.get("parent_id") != node["parent_id"]
                        or repair.get("completed_node_id") != target.get("node_id")
                        or repair.get("counterevidence_event_id") != nid or repair.get("repair_role") != "repair"
                        or resume.get("kind") != "subgoal" or resume.get("parent_id") != node["parent_id"]
                        or resume.get("completed_node_id") != target.get("node_id")
                        or resume.get("counterevidence_event_id") != nid or resume.get("repair_role") != "resume"
                        or resume.get("ordinal", 0) != repair.get("ordinal", 0) + 1):
                    raise ValueError("invalid counterevidence repair linkage")
        events = state.get("event_queue")
        if (not isinstance(events, list) or len(events) != len(set(events))
                or set(events) != {nid for nid, node in nodes.items() if node["kind"] == "event"}
                or events != sorted(events, key=lambda nid: int(nid.split("-")[-1]))):
            raise ValueError("EventQueue must contain every event exactly once in recording order")
        if seen != set(nodes):
            raise ValueError("unreachable task nodes")
        root_id = state["root_id"]
        root_achieved = nodes[root_id]["status"] == "achieved"
        if not state["queues"] and not root_achieved:
            raise ValueError("unfinished instruction must remain in depth-0 queue")
        if root_achieved and state["queues"]:
            raise ValueError("achieved root cannot have active queues")
        parent = None
        for depth, queue in enumerate(state["queues"]):
            plan = queue.get("plan_node_ids")
            if not isinstance(plan, list) or not plan or len(plan) != len(set(plan)):
                raise ValueError("invalid queue plan")
            if any(nid not in nodes or nodes[nid]["kind"] != "subgoal" or nodes[nid]["parent_id"] != parent for nid in plan):
                raise ValueError("invalid queue plan members")
            if queue["node_ids"] != plan[-len(queue["node_ids"]):]:
                raise ValueError("remaining queue must be a plan suffix")
            if any(nodes[nid]["status"] != "achieved" for nid in plan[:len(plan)-len(queue["node_ids"])]):
                raise ValueError("queue prefix must have achieved tasks")
            if queue["parent_id"] != parent or queue["depth"] != depth or not queue["node_ids"]:
                raise ValueError("invalid active TaskQueues path")
            if depth == 0 and queue["node_ids"] != [root_id]:
                raise ValueError("depth-0 queue must contain only the instruction")
            for i, nid in enumerate(queue["node_ids"]):
                node = nodes[nid]
                if node["parent_id"] != parent or node["kind"] != "subgoal" or node["status"] != ("not_started" if i else "in_progress"):
                    raise ValueError("invalid queue task")
            parent = queue["node_ids"][0]
        if type(state["next_id"]) is not int or state["next_id"] <= max(int(n.split("-")[-1]) for n in nodes):
            raise ValueError("invalid task ID sequence")


# Keep existing imports/checkpoint path and TaskTree model field compatible.
# The v4 schema and node kinds identify the upgraded event/subgoal representation.
TaskTree = EventTree
