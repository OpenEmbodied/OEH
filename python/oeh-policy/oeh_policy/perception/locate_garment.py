"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for fold_clothes, row
`perception.locate.garment`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()` (the garment locator `garment_locate.GarmentLocator`, imported only when
asked, since it needs OpenCV) and `service_module` (the socket service that serves it:
`python -m oeh_policy.perception.garment_locate_service --socket S --sam3-socket T --looks DIR`). `make(spec)` is the generic
client constructor (`locate.make`): the client speaks the same wire (`oeh.perception-locate.v1`) to whichever service listens at
the socket.

The garment service asks a SAM3 served elsewhere through the definition's `SharedSam3` and names each saved frame with the
definition's `look_name` (both moved there from the toast and block services in D4; those keep the old names).

Selectable, never selected by default: only a `plugins.rows` entry with this id composes it, and it needs the row
`perception.locate` too (that row carries the flat `review.rescue_skills.locate` block with the socket). Without it nothing
changes.
"""
from .locate import make
from .locate_definition import (Episodes, ImagesOnly, LiveMasks, LOCATOR_METHODS, MASK_SOURCE_METHODS, PROTOCOL, READING_FIELDS,
                                SERVICE, check_task_row, plain, receive, sam3_candidates, send, task_row_enabled, unpack,
                                validate_request)

__all__ = ["SERVICE", "PROTOCOL", "READING_FIELDS", "LOCATOR_METHODS", "MASK_SOURCE_METHODS", "LiveMasks", "ImagesOnly",
           "sam3_candidates", "Episodes", "plain", "validate_request", "send", "receive", "unpack", "make", "enabled",
           "validate_config", "TASK", "locator", "service_module", "ROW"]

ROW = "perception.locate.garment"
TASK = "fold_clothes"
service_module = "oeh_policy.perception.garment_locate_service"


def locator():
    """The garment locator class (a SAM3 mask of the garment on the head image, back-projected onto the cloth plane)."""
    from .garment_locate import GarmentLocator
    return GarmentLocator


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
