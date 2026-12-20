"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for store_laptop_and_headphones,
row `perception.locate.store`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()` (the store locator `store_locate.StoreLocator`, imported only when asked,
since it needs OpenCV) and `service_module` (the socket service that serves it:
`python -m oeh_policy.perception.store_locate_service --socket S --sam3-socket T --looks DIR`, or `--sam3-checkpoint C` on a
GPU). `make(spec)` is the generic client constructor (`locate.make`): the client speaks the same wire
(`oeh.perception-locate.v1`) to whichever service listens at the socket.

The store service takes the protocol, the request check, the socket frame, `Episodes`, `box_mask`, `png_request`, `_ask` and
`look_name` from the definition (D6; its own copies were the same code and keep their old names). Its `SharedSam3` stays in the
service: it picks each candidate's mask by label (the rack's every pixel unlike the border, the post's and the headphones'
filled box, the rest `box_mask`), where the definition's takes `box_mask` with make_toast's bread fallback.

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

ROW = "perception.locate.store"
TASK = "store_laptop_and_headphones"
service_module = "oeh_policy.perception.store_locate_service"


def locator():
    """The store locator class (the rack from its outline and the wrist's lines, the slot, the laptop, the headphones, their stand
    and its post)."""
    from .store_locate import StoreLocator
    return StoreLocator


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
