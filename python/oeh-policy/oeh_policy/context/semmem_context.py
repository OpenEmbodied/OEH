"""Semantic planning and its frozen STMem evidence; no execution-state projection or model calls.

Provider of the Service Definition `context.views` (oeh_policy.context.views_service), row `context.views.semantic_memory`
(F11): the views `semantic-snapshot` (model_context) and `observation-evidence` (evidence_slot), both unchanged. Function form
(docs/plugin-protocol.md R1.8): VIEWS, the listener `views` on the collect event context/views, `enabled`, `validate_config`.

Active for every configuration: it is the one Provider of both views, so a configuration without its row is unchanged. The
row lowers to no key; it records the Provider in `plugins.composed`. Its validator runs the definition's composition check
(views_service.check), as the other view rows' do. oeh_policy.semmem_context and oeh_policy.memory.semmem_context are this
module object (compatibility aliases).
"""
from ..contracts import plain
from ..memory.task_tree import policy_name
from .views_service import ROW_PREFIX


def evidence_slot(runtime, packet, *, fetched=None):
    """One supplied STMem bundle per observation/time, not a new measurement or search."""
    fetched = fetched or {}
    spatial = fetched.get("spatial") or packet.get("spatial_context") or {}
    scene = packet.get("scene_frame") or {}
    refs = [packet["observation_id"]] if packet.get("observation_id") else []
    if scene.get("frame_id"):
        refs.append(scene["frame_id"])
    for entity in spatial.get("entities", []):
        ref = entity.get("evidence")
        if isinstance(ref, str) and ref:
            refs.append(ref)
    refs = list(dict.fromkeys(refs))
    reference_times = {}
    if packet.get("observation_id"):
        reference_times[packet["observation_id"]] = packet.get("sim_time_s")
    if scene.get("frame_id"):
        reference_times[scene["frame_id"]] = scene.get("sim_time")
    for entity in spatial.get("entities", []):
        if entity.get("evidence"):
            reference_times.setdefault(entity["evidence"], entity.get("time"))
    tree = fetched.get("semantic")
    # A query-time view is not a new observation. The supplied current image is
    # the slot's default evidence; an explicitly cited entity uses its own time.
    timestamp = scene.get("sim_time", packet.get("sim_time_s"))
    last = tree["last_departure_time"] if tree else None
    current = tree["queues"][-1]["node_ids"][0] if tree and tree["queues"] else None
    return {"source": "stmem_context_delivery", "provided_at": timestamp,
            "observation_time_s": scene.get("sim_time", packet.get("sim_time_s")),
            "measurement_time": max((time for time in reference_times.values() if type(time) in (int, float)), default=None),
            "observation_id": packet.get("observation_id"),
            "scene_frame_id": scene.get("frame_id"), "status": spatial.get("status", "unknown"),
            "available_refs": refs, "owner_node_id": current,
            "reference_times_s": reference_times,
            "usable_for_departure": timestamp is not None and (last is None or timestamp > last)}


def model_context(runtime, packet, *, full=False, include_partial=True, evidence=None, fetched=None):
    fetched = fetched or {}
    slot = evidence_slot(runtime, packet, fetched=fetched) if evidence is None else evidence
    context = {"policy": policy_name(runtime.cfg.get("semmem")), "episode_id": runtime.episode_id,
               "evidence": {key: value for key, value in slot.items() if key != 'reference_times_s'}}
    tree = fetched.get("semantic")
    if tree:
        from ..memory.facade import semantic_context
        context.update(semantic_context(tree, full=full, include_partial=include_partial))
        from .leaf_dwell import model_view
        context['current_leaf_dwell'] = model_view(tree, packet)
    else:
        context.update(schema="oeh.semmem.base.v2", current_node=packet.get("instruction"), current_node_id=None)
    return plain(context)


NAME = "semantic_memory"
ROW = ROW_PREFIX + NAME
VIEWS = ("semantic-snapshot", "observation-evidence")


def enabled(cfg) -> bool:
    """Always: the projections are the semantic plan and evidence slot every semmem configuration's packets carry."""
    return True


def validate_config(cfg):
    """The definition's composition check (views_service.check): no view claimed twice, no required view without a Provider,
    no listener that is no view Provider. It changes nothing in the configuration."""
    from .. import plugins
    from .views_service import check
    check(plugins.HOST, cfg)


def views(runtime):
    """The projections of this module's views, the same for every runtime."""
    return (("semantic-snapshot", model_context), ("observation-evidence", evidence_slot))
