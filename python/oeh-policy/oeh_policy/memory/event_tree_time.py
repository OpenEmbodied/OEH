"""Simulation-second intervals and bounded history reads; no wall-clock ownership."""
import math
from .memory_time import TIME_DOMAIN, seconds

def source_time(source):
    return seconds(source.get("sim_time_s"))


def interval(start=None, end=None, state="pending"):
    return {"start_time_s": seconds(start), "end_time_s": seconds(end), "interval_state": state}


def begin(node, at):
    if node["interval_state"] == "pending":
        node.update(interval(at, state="open"))


def finish(node, at):
    at = seconds(at)
    if node["interval_state"] not in {"open", "pending"}:
        return
    if at is not None and node["start_time_s"] is not None and at < node["start_time_s"]:
        raise ValueError("node end time precedes its start")
    node.update(end_time_s=at, interval_state="closed")


def leaf_history(tree, tl, tr, *, offset=0, limit=32):
    """Closed overlap, open end = +infinity; unknown endpoints are not invented."""
    tl, tr = seconds(tl), seconds(tr)
    if tl is None or tr is None or tl > tr:
        raise ValueError("leaf_history requires a closed range 0 <= tl <= tr")
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError("leaf_history offset >= 0 and limit 1..32 required")
    nodes = tree.state["nodes"]
    matches, unknown = [], 0
    for nid, node in nodes.items():
        # Event children do not make an executable subgoal a history non-leaf.
        if any(nodes[child]["kind"] == "subgoal" for child in node["children"]):
            continue
        start, end = node["start_time_s"], node["end_time_s"]
        if start is None or (end is None and node["interval_state"] != "open"):
            unknown += 1
            continue
        effective_end = math.inf if end is None else end
        if start <= tr and effective_end >= tl:
            matches.append((start, effective_end, int(nid.split("-")[-1]), nid))
    matches.sort()
    selected = matches[offset:offset + limit]
    return {"schema": tree.state["schema"], "episode_id": tree.state["episode_id"],
            "revision": tree.revision, "time_domain": TIME_DOMAIN, "operation": "leaf_history",
            "interval": [tl, tr], "offset": offset, "limit": limit, "total": len(matches),
            "next_offset": offset + len(selected) if offset + len(selected) < len(matches) else None,
            "unknown_time_count": unknown, "nodes": [tree.model_node(row[3]) for row in selected]}
