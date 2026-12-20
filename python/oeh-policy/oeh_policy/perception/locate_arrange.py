"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for arrange_largest_number,
row `perception.locate.arrange`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()` (the arrange locator `arrange_locate.ArrangeLocator`, imported only when
asked, since it needs OpenCV) and `service_module` (the socket service that serves it:
`python -m oeh_policy.perception.arrange_locate_service --socket S --sam3-socket T --looks DIR [--read-accounts A,B]`, or
`--sam3-checkpoint C` on a GPU). `make(spec)` is the generic client constructor (`locate.make`): the client speaks the same wire
(`oeh.perception-locate.v1`) to whichever service listens at the socket.

This row owns the arrange locator and the arrange service. The digit readout's row (`perception.locate.digit`, D8) names the same
service, which answers the readout's label (`digit values`) besides the arrange labels: the two rows are one service, never
active together (R3.2). The arrange locator holds the readout's reader (`ArrangeLocator.reader` is `digit_locate.DigitReader`).

The arrange service takes the protocol, the request check, `Episodes`, `plain`, `SECONDS`, the socket frame, `png_request`, `_ask`
and the two constants from the definition (D10; its own copies were the same code and keep their old names). Its `SharedSam3` and
`box_mask` stay in the service: its `SharedSam3` reads the head camera only and writes that frame when built (one first look per
attempt), and its `box_mask` takes the box as given where the definition's casts it to integers.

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

ROW = "perception.locate.arrange"
TASK = "arrange_largest_number"
service_module = "oeh_policy.perception.arrange_locate_service"  # also serves the digit readout (row perception.locate.digit)


def locator():
    """The arrange locator class (the digits and the pads behind the default Locator's calls: `observe`, then `locate`)."""
    from .arrange_locate import ArrangeLocator
    return ArrangeLocator


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
