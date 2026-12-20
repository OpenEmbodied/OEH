"""Memory-owned public task background; no inferred task rules or planning state."""
import json
from .records import RecordStore


def load_task_context(path, task):
    """Read the existing benchmark note without altering legacy zero-policy semantics."""
    if not task:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    base = task[:-len("_random")] if task.endswith("_random") else task
    note = data["notes"].get(base)
    if note is None:
        return None
    context = {"task": base, "process": note}
    if "no_arm_return" in data:
        context["requires_arm_return"] = base not in data["no_arm_return"]
    return context


class TaskDesc(RecordStore):
    def observe(self, packet):
        previous = self.latest()
        value = dict(previous["description"]) if previous else {}
        # task_notes (G7 notes_store) is present only with a store, so default descriptions are unchanged.
        for key in ("instruction", "task_context", "task_spec", "task_notes"):
            if key in packet and packet[key] is not None:
                value[key] = packet[key]
        if previous is None or value != previous["description"]:
            self.append({"description": value}, time_s=packet.get("sim_time_s"))

    def get(self):
        latest = self.latest()
        return latest["description"] if latest else {}
