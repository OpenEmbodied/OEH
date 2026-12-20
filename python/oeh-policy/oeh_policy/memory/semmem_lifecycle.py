"""Episode closure is lifecycle bookkeeping, never task-completion evidence."""
import json
import os
from pathlib import Path


def close_episode(runtime, reason):
    if not runtime.cfg.get("semmem"):
        return None
    directory = Path(runtime.output) / "semmem"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "episode-closeout.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("episode_id") != runtime.episode_id:
            raise ValueError("SemMem closeout episode identity mismatch")
        current_schema = saved.get("schema") == "oeh.semmem.episode-closeout.v3"
        tree = getattr(runtime, "task_tree", None)
        if tree is not None and not tree.state["episode_closed"]:
            # Validate the coordinate's schema before mutating persisted intervals.
            # Sanitizing only the returned record would leave invented tree times.
            tree.close_intervals(saved.get("closed_time_s") if current_schema else None)
        if not current_schema:
            # Preserve the original file, expose no unverified legacy coordinate.
            return {k: v for k, v in saved.items() if k not in {"closed_step", "native_step", "closed_at"}} | {"closed_time_s": None}
        return saved
    tree = getattr(runtime, "task_tree", None)
    clock = getattr(runtime, "memory_clock", None)
    at = clock.now if clock is not None and clock.last is not None and not getattr(clock, "uncertain", False) else None
    if reason == "runner_failed":
        # Clock invalidation RPC may itself have failed after ambiguous physics.
        at = None
    if tree is not None:
        # Missing authoritative clocks remain unknown.
        tree.close_intervals(at)
    state = tree.state if tree else {}
    root = state.get("nodes", {}).get(state.get("root_id"), {})
    record = {"schema": "oeh.semmem.episode-closeout.v3", "episode_id": runtime.episode_id,
        "lifecycle_status": "closed", "reason": reason, "closed_time_s": state.get("episode_end_time_s", at),
        "tree_revision": state.get("revision"),
        "root_status_at_close": root.get("status"),
        "achievement_assessment": "reported_achieved" if root.get("status") == "achieved" else "unconfirmed",
        "assessment_source": "stored_primary_llm_plan" if tree else None,
        "pending_node_ids": [list(q["node_ids"]) for q in state.get("queues", [])],
        "completion_evidence_added": False}
    pending = path.with_suffix(".tmp")
    try:
        with pending.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    runtime.emit("semmem_episode_closed", record)
    return record
