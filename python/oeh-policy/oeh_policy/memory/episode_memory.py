"""Episode ownership for non-spatial memory, without model calls or dispatch."""
from pathlib import Path
from .action_history import ActionHistory
from .module_desc import ModuleDesc
from .state_registry import StateRegistry
from .task_desc import TaskDesc


class EpisodeMemory:
    def __init__(self, directory):
        directory = Path(directory)
        self.task_desc = TaskDesc(directory / "task-desc.jsonl")
        self.module_desc = ModuleDesc()
        self.state_registry = StateRegistry(directory / "state-registry.jsonl")
        self.action_history = ActionHistory(directory / "action-history.jsonl")

    def observe(self, packet, observation):
        self.task_desc.observe(packet)
        self.state_registry.observe(packet, observation)

    def query(self, module, **options):
        stores = {"task_desc": self.task_desc, "state_registry": self.state_registry,
                  "action_history": self.action_history}
        if module == "module_desc":
            return self.module_desc.get(**options)
        if module not in stores:
            raise ValueError("unknown episode memory module")
        return stores[module].query(**options)
