"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for fasten_screws, row
`perception.locate.fasten`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()` (the fasten locator `fasten_locate.FastenLocator`, imported only when asked,
since it needs OpenCV) and `service_module` (the socket service that serves it:
`python -m oeh_policy.perception.fasten_locate_service --socket S`, CPU only, no SAM3). `make(spec)` is the generic client
constructor (`locate.make`): the client speaks the same wire (`oeh.perception-locate.v1`) to whichever service listens at the socket.

The fasten service reads colour and one table homography on the head camera, and the wrist cameras' drawn bolt and nut
(`fasten_wrist`, imported by the locator when a `seat_` or `lying_` label is asked); it asks no SAM3 and saves no frame. It still
reaches the protocol, the request check, `Episodes`, `plain`, `SECONDS`, `ImagesOnly` (as `locate_service._ImagesOnly`) and the socket
frame through `locate_service` and `review_locate`, which re-export the definition's objects: the file is left byte-unchanged (D7)
because the branch exp/precision-fasten-r1d adds it too, and any edit here would be an add/add conflict there.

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

ROW = "perception.locate.fasten"
TASK = "fasten_screws"
service_module = "oeh_policy.perception.fasten_locate_service"


def locator():
    """The fasten locator class (the bolts and nuts by colour through one table homography on the head camera; a held nut over
    its bolt, and a nut lying under a hand, from that arm's wrist camera)."""
    from .fasten_locate import FastenLocator
    return FastenLocator


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
