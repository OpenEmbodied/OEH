"""Bounded model projection; the on-disk object archive remains complete.

Provider of the Service Definition `context.views` (oeh_policy.context.views_service), row `context.views.spatial_memory`
(F9): the view `spatial-snapshot` (spatial_context), unchanged. Function form (docs/plugin-protocol.md R1.8): VIEWS, the
listener `views` on the collect event context/views, `enabled`, `validate_config`.

Active for every configuration: it is the one Provider of the view, so a configuration without its row is unchanged. The row
lowers to no key; it records the Provider in `plugins.composed`. Its validator runs the definition's composition check
(views_service.check), as the scene metadata row's does. oeh_policy.memory_context and oeh_policy.memory.memory_context are
this module object (compatibility aliases).
"""
import copy
import json

from .views_service import ROW_PREFIX


def spatial_context(snapshot, *, max_entities=12, max_chars=24000, entity_ids=()):
    preferred = set(entity_ids)
    entities = snapshot.get("entities", [])
    ordered = sorted(entities, key=lambda e: (e.get("entity_id") not in preferred,
        e.get("visibility") != "visible", e.get("age_s", 0), e.get("entity_id", "")))
    result = {"schema": "oeh.stmem.compact.v1", "snapshot_time": snapshot.get("snapshot_time"),
              "status": snapshot.get("status", "ok"), "entities": [], "total_entities": len(entities),
              "description_states":copy.deepcopy(snapshot.get("description_states",{})),
              "pending_observations":snapshot.get("pending_observations",0),
              "initial_review_status":snapshot.get("initial_review_status","unknown"),
              "omitted_entities": len(entities), "history": "Query resolve/current/at/trajectory; unseen is not absent."}
    fields = ("entity_id", "label", "camera", "detector_label", "description_status", "identity_status", "lifecycle", "instruction_mentioned", "interactable", "avoid_interaction", "time", "frame_id", "box", "model_dimensions",
              "visibility", "motion", "age_s", "velocity_m_s", "angular_velocity_rad_s",
              "position_uncertainty_m", "orientation_ambiguous", "observed_or_predicted", "evidence")
    for entity in ordered[:max_entities]:
        item = {k: copy.deepcopy(entity[k]) for k in fields if k in entity}
        item["label"] = str(item.get("label", ""))[:100]
        item["description"] = str(entity.get("description", ""))[:180]
        if entity.get("label_validation") is not None:
            item["label_validation"] = {k:copy.deepcopy(entity["label_validation"].get(k)) for k in ("valid","label")}
        result["entities"].append(item)
        if len(json.dumps(result, ensure_ascii=True)) > max_chars:
            result["entities"].pop()
            break
    result["omitted_entities"] = len(entities)-len(result["entities"])
    return result


NAME = "spatial_memory"
ROW = ROW_PREFIX + NAME
VIEWS = ("spatial-snapshot",)


def enabled(cfg) -> bool:
    """Always: the projection is the spatial memory every bounded stmem configuration's packets show."""
    return True


def validate_config(cfg):
    """The definition's composition check (views_service.check): no view claimed twice, no required view without a Provider,
    no listener that is no view Provider. It changes nothing in the configuration."""
    from .. import plugins
    from .views_service import check
    check(plugins.HOST, cfg)


def views(runtime):
    """The projection of this module's view, the same for every runtime."""
    return (("spatial-snapshot", spatial_context),)
