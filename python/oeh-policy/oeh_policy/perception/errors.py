"""Recoverable measurement rejection, distinct from transport/configuration faults."""
import copy

from .memory_evidence_definition import GEOMETRY_UNAVAILABLE


class MetricScaleUnavailable(ValueError):
    code = GEOMETRY_UNAVAILABLE  # "multiview_metric_scale_inconsistent": the evidence's vocabulary (scene.memory_evidence)
    message = "inconsistent predicted camera baseline scale"

    def __init__(self, diagnostics=None):
        super().__init__(self.message)
        self.diagnostics = copy.deepcopy(diagnostics or {})


def raise_inference_error(response):
    """Bridge the pinned pre-fix service's exact rejection without relaxing it.

    Other ValueErrors remain fatal. This permits a new episode worker to use an
    unchanged shared service while older episodes still own that service.
    """
    if response.get("error_code") == MetricScaleUnavailable.code or response.get("error") == (
            "ValueError: " + MetricScaleUnavailable.message):
        raise MetricScaleUnavailable(response.get("diagnostics"))
    if response.get("error"):
        raise RuntimeError(response["error"])
