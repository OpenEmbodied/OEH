"""Explicit legacy provenance conversion; never infer time from /25 or old seconds."""
import copy
import hashlib
import json
from pathlib import Path
from .clock import TIME_DOMAIN, validate_clock  # through the Provider module of `memory.clock`


def verified_mapping(provenance, episode_id):
    if provenance is None:
        return {}
    if provenance.get("episode_id") != episode_id or not provenance.get("evidence_artifact"):
        raise ValueError("migration requires episode identity and archived physical-clock evidence")
    raw = Path(provenance["evidence_artifact"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != provenance.get("sha256"):
        raise ValueError("migration evidence digest mismatch")
    evidence = json.loads(raw)
    if evidence.get("episode_id") != episode_id:
        raise ValueError("migration evidence episode mismatch")
    result, identity, last_tick = {}, None, -1
    for row in evidence["observations"]:
        step = row["native_step"]
        if type(step) is not int or step < 0 or step in result:
            raise ValueError("invalid/duplicate legacy mapping coordinate")
        clock = validate_clock(row["clock"])
        current = tuple(clock[k] for k in ("epoch", "origin_tick", "physics_dt_s"))
        if identity is not None and identity != current or clock["physics_tick"] < last_tick:
            raise ValueError("inconsistent legacy physical-clock provenance")
        identity, last_tick = current, clock["physics_tick"]
        result[step] = clock["sim_time_s"]
    return result


def upgrade_tree(saved, provenance=None):
    """Unknown legacy endpoints stay unknown. Raw bytes are archived on first write."""
    mapping = verified_mapping(provenance, saved["episode_id"])
    state = copy.deepcopy(saved)
    active = {q["node_ids"][0] for q in state["queues"]}
    pending = {nid for q in state["queues"] for nid in q["node_ids"][1:]}
    for nid, node in state["nodes"].items():
        source = node.get("source", {})
        if "start_step" in node:
            start, end = mapping.get(node.pop("start_step")), mapping.get(node.pop("end_step"))
        elif node["kind"] == "event":
            key = source.get("native_step") if node.get("event_type") == "failed_replan" else source.get("observation_step", source.get("native_step"))
            start = end = mapping.get(key)
        else:
            start = None
            end = mapping.get(node.get("departure", node.get("completion", {})).get("source", {}).get("native_step"))
        node.update(start_time_s=start, end_time_s=end,
            interval_state=node.get("interval_state", "closed" if node["kind"] == "event" else "open" if nid in active else "pending" if nid in pending else "closed"))
    # Unverified legacy seconds and wall times must not reappear in semantic views.
    def clean(value):
        if isinstance(value, list):
            return [clean(v) for v in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key in {"native_step", "observation_step", "step_domain", "last_step", "episode_end_step", "capture_time", "linked_at", "recorded_at", "closed_at"}:
                continue
            if key in {"evidence_time", "sim_time_s", "provided_at", "evidence_provided_at", "last_leaf_time", "last_departure_time"}:
                result[key] = None
            else:
                result[key] = clean(item)
        return result
    state = clean(state)
    known = [v for n in state["nodes"].values() for v in (n["start_time_s"], n["end_time_s"]) if v is not None]
    state.update(schema="oeh.semmem.event-tree.v6", time_domain=TIME_DOMAIN,
        last_time_s=max(known) if known else None, last_departure_time=None,
        episode_closed=saved.get("episode_closed", False),
        migration={"source_schema": saved["schema"], "strategy": "verified_physical_samples" if mapping else "unknown_legacy_times",
            "evidence_artifact": provenance.get("evidence_artifact") if provenance else None,
            "sha256": provenance.get("sha256") if provenance else None})
    if "episode_end_step" in saved:
        state["episode_end_time_s"] = mapping.get(saved["episode_end_step"])
    return state
