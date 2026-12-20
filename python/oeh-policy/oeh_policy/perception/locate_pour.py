"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for pour_liquid_into_cup, row
`perception.locate.pour`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()` and `service_module`. `make(spec)` is the generic client constructor
(`locate.make`): the client speaks the same wire (`oeh.perception-locate.v1`) to whichever service listens at the socket.

Pour's locator is not one of its own from scratch: `PourLocator` is the default Locator (`pose_locate.Locator`) with the bottle and
the cup read standing on the table. Its body stays in `pour_locate` and takes the base class and `confidence_of` as arguments
(`pour_locate.locator_class`), so the locator module imports no part of the default provider. This module is where pour meets the
default provider: `locator()` hands the body `pose_locate.Locator` and `pose_locate.confidence_of`; `register()` adds the two labels
to the shared tables (`pose_library.CLASS_OF` and the locate service's `PROMPTS`); `main()` runs the default locate service with
them. Each imports what it needs only when called, so loading the Provider (to validate a configuration in the policy's
environment) imports neither OpenCV nor SAM3.

`service_module` is `oeh_policy.perception.pour_locate`, the command the H100's pour socket runs:
`python -m oeh_policy.perception.pour_locate --socket S --sam3-checkpoint C --library DIR`. Its `register`, `pour_locator` and
`main` forward here, so that command and the review-ladder scripts (pour_fit.py, h100_equiv.py) are unchanged.

Selectable, never selected by default: only a `plugins.rows` entry with this id composes it, and it needs the row
`perception.locate` too (that row carries the flat `review.rescue_skills.locate` block with the socket). Without it nothing
changes.
"""
from functools import lru_cache
import sys

from . import pour_locate
from .locate import make
from .locate_definition import (Episodes, ImagesOnly, LiveMasks, LOCATOR_METHODS, MASK_SOURCE_METHODS, PROTOCOL, READING_FIELDS,
                                SERVICE, check_task_row, plain, receive, sam3_candidates, send, task_row_enabled, unpack,
                                validate_request)

__all__ = ["SERVICE", "PROTOCOL", "READING_FIELDS", "LOCATOR_METHODS", "MASK_SOURCE_METHODS", "LiveMasks", "ImagesOnly",
           "sam3_candidates", "Episodes", "plain", "validate_request", "send", "receive", "unpack", "make", "enabled",
           "validate_config", "TASK", "locator", "service_module", "ROW", "register", "main"]

ROW = "perception.locate.pour"
TASK = "pour_liquid_into_cup"
service_module = "oeh_policy.perception.pour_locate"


@lru_cache(maxsize=None)
def locator():
    """`PourLocator`: the default Locator with the bottle and the cup read standing (`pour_locate.locator_class`). Built once, on
    the default provider's class as it is at the first call (`main()` builds it before it hands it to the service)."""
    from . import pose_locate
    return pour_locate.locator_class(pose_locate.Locator, pose_locate.confidence_of)


def register() -> None:
    """Add the labels `bottle` and `cup` to the class table and the locate service's SAM3 prompts; a label already there with
    another meaning is an error, not overwritten. Twice is the same as once."""
    from . import locate_service
    from .pose_library import CLASS_OF
    for table, new in ((CLASS_OF, pour_locate.CLASSES), (locate_service.PROMPTS, pour_locate.PROMPTS)):
        for label, value in new.items():
            if table.setdefault(label, value) != value:
                raise ValueError(f"locate label {label!r} is already taken")


def main() -> None:
    """The default locate service, serving only the pour labels with `PourLocator`."""
    register()
    if "--labels" not in sys.argv:
        sys.argv += ["--labels", ",".join(pour_locate.LABELS)]
    from . import locate_service, pose_locate
    pose_locate.Locator = locator()  # this process serves only these labels: the service builds its Locator by that name
    locate_service.main()


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
