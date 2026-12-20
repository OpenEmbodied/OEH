"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for play_tic_tac_toe, row
`perception.locate.ttt`.

Function form (docs/plugin-protocol.md R1.8), the per-task variant D2 starts: everything `perception.locate` exports, plus
`TASK`, `locator()` (the board locator `ttt_locate.TttLocator`, imported only when asked) and `service_module` (the socket
service that serves it: `python -m oeh_policy.perception.ttt_locate_service --socket S`). `make(spec)` is the generic
constructor of the client behind `api.locate`: the client speaks the same wire (`oeh.perception-locate.v1`) to whichever service
listens at the socket, so a task's socket is its row's whole difference.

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

ROW = "perception.locate.ttt"
TASK = "play_tic_tac_toe"
service_module = "oeh_policy.perception.ttt_locate_service"


def locator():
    """The board locator class (colour and shape on the head image; no SAM3, so the service builds no segmenter)."""
    from .ttt_locate import TttLocator
    return TttLocator


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
