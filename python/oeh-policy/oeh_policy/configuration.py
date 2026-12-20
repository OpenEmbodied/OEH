"""Cross-layer compatibility parsing for the existing flat configuration.

This application boundary may inspect multiple layers, but never mutates the
caller. Legacy field names remain readable; context behavior belongs to Context.
"""
import copy
import math
from pathlib import Path


def validate_stmem(cfg):
    result = copy.deepcopy(cfg.get("stmem"))
    if not isinstance(result, dict):
        raise ValueError("review-stmem requires a stmem configuration")
    if cfg.get("benchmark", "robodojo") != "robodojo":
        raise ValueError("review-stmem is currently integrated with RoboDojo only")
    for key in ("python", "da3_checkpoint", "sam3_checkpoint", "calibration_file"):
        if not isinstance(result.get(key), str) or not Path(result[key]).is_absolute():
            raise ValueError(f"stmem.{key} requires an absolute deployed path")
    if result.get("inference_socket") and not Path(result["inference_socket"]).is_absolute():
        raise ValueError("stmem.inference_socket must be absolute")
    result.setdefault("perception_seconds", 20.)
    result.setdefault("startup_seconds", 60.)
    result.setdefault("camera", "cam_head")
    result.setdefault("labels", [])
    result.setdefault("device", "cuda")
    result.setdefault("perception_policy", "foundation-models")
    if result["perception_policy"] != "foundation-models":
        raise ValueError("unsupported perception policy; alternatives are design only")
    if any(k in result for k in ("visual_review_every", "visual_review_max_calls")):
        raise ValueError("visual review settings are retired; Memory cannot request LLM re-evaluation")
    # Historical experiment configs remain readable, but no helper options reach the worker.
    for key in ("semantic", "semantic_reasoning_effort", "discover_every", "describe_every",
                "description_mode", "description_timeout_s", "description_batch_size",
                "description_queue_limit", "identity_mode", "geometry_review_threshold"):
        result.pop(key, None)
    result.setdefault("observation_confidence_threshold",.6)
    if type(result["observation_confidence_threshold"]) not in (int,float) or not 0 < result["observation_confidence_threshold"] <= 1:raise ValueError("invalid observation confidence threshold")
    result.setdefault("max_objects", 24)
    result.setdefault("max_query_calls", 4)
    result.setdefault("perception_every", 1)
    if "task_protocol" in result and (result["task_protocol"] != "press_by_number-public-v1"
                                      or cfg["review"].get("task") != "press_by_number"):
        raise ValueError("unknown or mismatched STMem public task protocol")
    if "context_max_entities" in result:
        result.setdefault("context_max_chars", 24000)
        for key in ("context_max_entities", "context_max_chars"):
            if type(result[key]) is not int or result[key] < 1:
                raise ValueError(f"positive integer stmem.{key} required")
        if result["context_max_chars"] < 2000:
            raise ValueError("stmem context_max_chars must allow a compact spatial header")
    for key in ("perception_seconds", "startup_seconds"):
        if isinstance(result[key], bool) or not isinstance(result[key], (int, float)) or not math.isfinite(result[key]) or not 0 < result[key] <= (600 if key == "startup_seconds" else 60):
            raise ValueError(f"invalid stmem.{key}")
    for key in ("max_objects", "max_query_calls", "perception_every"):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f"positive integer stmem.{key} required")
    if result["camera"] not in {"cam_head", "cam_left_wrist", "cam_right_wrist"}:
        raise ValueError("unknown stmem camera")
    if "multiview" in result:
        from .perception.multiview_models import validate_multiview
        result["multiview"] = validate_multiview(result["multiview"], result["camera"])
        edge = result.get("max_edge", 504)
        if type(edge) is not int or edge < 28 or edge % 14:
            raise ValueError("multiview max_edge must be a positive multiple of 14, at least 28")
    if not isinstance(result["labels"], list) or not result["labels"] or not all(isinstance(s, str) and s.strip() for s in result["labels"]):
        raise ValueError("stmem.labels must list nonempty concepts")
    review = cfg["review"]
    if review["teacher"].get("channel", "python") != "python" or review.get("schedule") == "on_stall":
        raise ValueError("review-stmem currently requires the Python every-chunk teacher")
    if review["call_seconds"] + review["first_call_extra_seconds"] + 15 >= 120:
        raise ValueError("review-stmem policy call including transport reserve must be strictly below 120 seconds")
    if result["perception_seconds"] >= review["call_seconds"]-review["hold_reserve_s"]:
        raise ValueError("perception must leave a teacher execution window")
    if review["teacher"]["api"] not in {"codex_app_server", "openai_responses"}:
        raise ValueError("review-stmem requires codex_app_server or openai_responses")
    return result


# Internal ownership only: these are not new public JSON fields or defaults.
_STMEM_FIELDS = {
    'perception': frozenset({'python', 'da3_checkpoint', 'sam3_checkpoint',
        'calibration_file', 'camera', 'device', 'labels', 'perception_policy',
        'perception_seconds', 'startup_seconds', 'max_objects', 'perception_every',
        'inference_socket', 'max_edge', 'mask_threshold', 'multiview'}),
    'memory': frozenset({'observation_confidence_threshold'}),
    'context': frozenset({'max_query_calls', 'context_max_entities', 'context_max_chars'}),
    'execution': frozenset({'task_protocol'}),
}
_WORKER_FIELDS = _STMEM_FIELDS['perception'] - {
    'python', 'startup_seconds', 'calibration_file', 'camera'}
_RETIRED_STMEM_FIELDS = frozenset({'semantic', 'semantic_reasoning_effort',
    'discover_every', 'describe_every', 'description_mode', 'description_timeout_s',
    'description_batch_size', 'description_queue_limit', 'identity_mode',
    'geometry_review_threshold'})


class StmemConfiguration:
    """Detached internal projections of an already normalized legacy STMem block.

    No validation, defaults or identity fields are added here. Every returned
    mapping is caller-owned, including nested values. Unknown extension names
    are registered but their values never reach module or worker settings.
    """
    def __init__(self, normalized):
        self._owners = {owner: {key: copy.deepcopy(value)
            for key, value in normalized.items() if key in fields}
            for owner, fields in _STMEM_FIELDS.items()}
        self._sources = {key: {'source': 'stmem.' + key, 'owner': owner}
            for owner, fields in _STMEM_FIELDS.items() for key in normalized if key in fields}
        for key in normalized.keys() - self._sources.keys():
            self._sources[key] = {'source': 'stmem.' + key,
                'owner': 'retired' if key in _RETIRED_STMEM_FIELDS else 'unowned'}

    def for_owner(self, owner):
        return copy.deepcopy(self._owners[owner])

    def worker_settings(self):
        return {key: value for key, value in self.for_owner('perception').items()
                if key in _WORKER_FIELDS}

    def diagnostics(self):
        # Names/source paths only, never unknown values or credential contents.
        return copy.deepcopy(self._sources)


def stmem_configuration(runtime):
    """Use runtime assembly's projection; support lightweight test/adaptor runtimes."""
    settings = getattr(runtime, 'stmem_configuration', None)
    return settings if settings is not None else StmemConfiguration(runtime.cfg.get('stmem', {}))
