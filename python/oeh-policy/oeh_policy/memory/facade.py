"""Transport-independent access to existing specialized memory backends.

No model client, prompt, reply queue or policy authority lives here. Future
certified-policy adapters can use these same domain operations; this interface
does not itself issue certificates or enable model calls.
"""
import copy


def query_tree(tree, value):
    if not isinstance(value, dict):
        raise ValueError("task_tree_query must be an object")
    extra = {"tl", "tr", "offset", "limit"} if value.get("operation") == "leaf_history" else set()
    if set(value) != {"kind", "operation", "node_id"} | extra or value["kind"] != "task_tree_query":
        raise ValueError("task_tree_query requires kind, operation and node_id")
    if tree is None:
        raise ValueError("task-tree policy is not enabled")
    return tree.query(value["operation"], value["node_id"], **{k: value[k] for k in extra})


def semantic_context(snapshot, *, full=False, include_partial=True):
    """Reuse the existing pure planning projection against a detached committed state."""
    from .task_tree import TaskTree
    view = TaskTree.__new__(TaskTree)
    view.state = snapshot
    return view.context(full=full, include_partial=include_partial)


class MemoryFacade:
    def __init__(self, *, episode=None, spatial=None, semantic=None):
        self.episode = episode
        self.spatial = spatial
        self.semantic = semantic

    def task_background(self):
        """Small synchronous snapshot for recovery preparation; never infer content."""
        return copy.deepcopy(self.episode.task_desc.get()) if self.episode is not None else {}

    async def read_snapshot(self, module):
        """Read only the last published domain snapshot, never refresh or infer.

        Record modules return their latest committed record; paginated history
        remains available through query. There is no cross-module transaction.
        """
        if module == "stmem":
            backend = self.spatial
            if backend is not None:
                return copy.deepcopy(await backend.read_snapshot())
        elif module == "semmem":
            backend = self.semantic
        elif module in {"task_desc", "module_desc", "state_registry", "action_history"}:
            backend = getattr(self.episode, module) if self.episode is not None else None
        else:
            raise ValueError("unknown memory module")
        if backend is None:
            return {"status": "not_observed", "snapshot": None,
                    "availability": {"status": "unavailable"}}
        result = copy.deepcopy(backend.read_snapshot())
        if module == "semmem":
            result["restored"] = bool(getattr(backend, "restored", False))
        return result

    async def read_scene_frame(self, *, frame_id=None, now=None, metadata_only=False):
        """Existing original-frame references only; no image export or inference."""
        if self.spatial is None:
            return None
        options = {"frame_id": frame_id, "now": now}
        if metadata_only:
            options["metadata_only"] = True
        return copy.deepcopy(await self.spatial.read_scene_frame(**options))

    async def query(self, module, request=None, *, now=None):
        request = copy.deepcopy(request) if request is not None else {}
        if not isinstance(request, dict):
            raise ValueError("memory query must be an object")
        if module == "stmem":
            if self.spatial is None:
                raise ValueError("spatial memory is not enabled")
            result = await self.spatial.query(request, now)
        elif module == "semmem":
            result = query_tree(self.semantic, request)
        elif module in {"task_desc", "module_desc", "state_registry", "action_history"}:
            if self.episode is None:
                raise ValueError("episode memory is not enabled")
            result = self.episode.query(module, **request)
        else:
            raise ValueError("unknown memory module")
        return copy.deepcopy(result)

    async def set_working_set(self, value, *, now, observation_id):
        if self.spatial is None:
            raise ValueError("spatial memory is not enabled")
        return copy.deepcopy(await self.spatial.set_working_set(copy.deepcopy(value), now, observation_id))

    async def update_spatial(self, value, *, now, call_id):
        if self.spatial is None:
            raise ValueError("spatial memory is not enabled")
        return copy.deepcopy(await self.spatial.update(copy.deepcopy(value), now, call_id))

    def update_semantic(self, value, *, source):
        if self.semantic is None:
            raise ValueError("task-tree policy is not enabled")
        return copy.deepcopy(self.semantic.update(copy.deepcopy(value), source=copy.deepcopy(source)))
