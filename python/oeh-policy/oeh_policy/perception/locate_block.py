"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for stack_blocks, row
`perception.locate.block`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()` (the block locator `block_locate.BlockLocator`, imported only when asked,
since it needs OpenCV) and `service_module` (the socket service that serves it:
`python -m oeh_policy.perception.block_locate_service --socket S --sam3-socket T --looks DIR`). `make(spec)` is the generic
client constructor (`locate.make`): the client speaks the same wire (`oeh.perception-locate.v1`) to whichever service listens at
the socket.

The block service asks a SAM3 served elsewhere through the definition's `SharedSam3` and names each saved frame with the
definition's `look_name` (D5 switched it from toast_locate_service's copy of `SharedSam3`; `look_name` moved to the definition
in D4 and keeps its old name `block_locate_service.look_name`).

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

ROW = "perception.locate.block"
TASK = "stack_blocks"
service_module = "oeh_policy.perception.block_locate_service"


def locator():
    """The block locator class (SAM3 boxes for "block" on the head image, each measured across the camera ray on the table)."""
    from .block_locate import BlockLocator
    return BlockLocator


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
