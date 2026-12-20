"""Model presentation of scene metadata. Never changes originals, calibration or image items.

Provider of the Service Definition `context.views` (oeh_policy.context.views_service), row `context.views.scene_metadata`
(F8): the views `scene-frame` (scene_frame_model_view) and `frames-query` (frames_query_model_view), unchanged. Function form
(docs/plugin-protocol.md R1.8): VIEWS, the listener `views` on the collect event context/views, `enabled`, `validate_config`.

Active for every configuration: it is the one Provider of both views, so a configuration without its row is unchanged. The
row lowers to no key; it records the Provider in `plugins.composed`. Its validator runs the definition's composition check
(views_service.check), so an ambiguous or incomplete set of views is refused before start whether or not this row is composed.
"""
import copy

from .views_service import ROW_PREFIX

IMAGE_FIELDS = ("camera", "frame_id", "sim_time", "k", "size", "original_size", "status")


def scene_frame_model_view(frame):
    result = {k: copy.deepcopy(frame[k]) for k in ("frame_id", "sim_time") if k in frame}
    images = frame.get("images", [])
    result["images"] = [{k: copy.deepcopy(im[k]) for k in IMAGE_FIELDS if k in im} for im in images]
    if frame.get("missing_images"):
        result["missing_images"] = [{k: copy.deepcopy(im[k]) for k in IMAGE_FIELDS if k in im}
                                    for im in frame["missing_images"]]
    refs = [im.get("entity_state_refs", []) for im in images]
    if refs and all(row == refs[0] for row in refs):
        result["entity_state_refs"] = copy.deepcopy(refs[0])
    elif refs:
        result["camera_entity_state_refs"] = {im.get("camera"): copy.deepcopy(im.get("entity_state_refs", [])) for im in images}
    return result


def frames_query_model_view(result):
    # Historical pages can contain multiple times per camera; retain references per image.
    value = {k: v for k, v in result.items() if k not in ("images", "missing_images")}
    for key in ("images", "missing_images"):
        value[key] = [{k: copy.deepcopy(v) for k, v in im.items()
                       if k in IMAGE_FIELDS or k == "entity_state_refs"} for im in result.get(key, [])]
    return value


NAME = "scene_metadata"
ROW = ROW_PREFIX + NAME
VIEWS = ("scene-frame", "frames-query")


def enabled(cfg) -> bool:
    """Always: these projections are the scene metadata every configuration's packets show."""
    return True


def validate_config(cfg):
    """The definition's composition check (views_service.check): no view claimed twice, no required view without a Provider,
    no listener that is no view Provider. It changes nothing in the configuration."""
    from .. import plugins
    from .views_service import check
    check(plugins.HOST, cfg)


def views(runtime):
    """The projections of this module's views, the same for every runtime."""
    return (("scene-frame", scene_frame_model_view), ("frames-query", frames_query_model_view))
