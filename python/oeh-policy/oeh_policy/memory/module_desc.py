"""Memory-owned purpose lookup, excluding interactive action instructions."""
from ..llm_contract import module_description


class ModuleDesc:
    def __init__(self):
        # Load marked purpose regions once; Context owns the full action contract.
        self._snapshot = module_description(task_tree=True)

    def read_snapshot(self):
        return {"status": "ok", "snapshot": self._snapshot}

    def get(self, *, task_tree=False):
        return module_description(task_tree=task_tree)
