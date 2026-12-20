"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition) for arrange_largest_number's digit
readout, row `perception.locate.digit`.

Function form (docs/plugin-protocol.md R1.8), the per-task form `perception.locate.ttt` (D2) started: everything
`perception.locate` exports, plus `TASK`, `locator()`, `service_module`, and the readout's own two names, `LABEL` and `readout()`.
`make(spec)` is the generic client constructor (`locate.make`): the client speaks the same wire (`oeh.perception-locate.v1`) to
whichever service listens at the socket.

The readout is the arrange task's digits read off the head image: `digit_locate` fits every digit-coloured region to the published
glyph outlines (`DigitReader`, which the arrange locator holds as its `reader`), and `digit_read` letters those fits on the head
image and asks a model which digit each letter marks (the label `digit values`, a request with `judge`). It has no service of its
own. The arrange service (`python -m oeh_policy.perception.arrange_locate_service ... --read-accounts A,B`) answers that label with
the arrange locator of the attempt, so `service_module` names that service. The row names it; it does not own it. The service file,
the arrange locator, and the service's own `SharedSam3` and `box_mask` belong to the arrange row (`perception.locate.arrange`, D10),
which migrated them; the two rows are never active together (R3.2). This row's files are `digit_locate.py`, `digit_read.py` and this module, and none of them changes the arrange service.

`locator()` is `digit_locate.DigitReader`: the reader the arrange locator builds (`ArrangeLocator.reader`), not a per-attempt
locator of its own (it takes the glyphs and the learned colours, so `Episodes` cannot build it). `readout()` is the module
`digit_read` (`lettered`, `read`). It makes the service-internal model call: one read-only, ephemeral `codex exec` session per
read, on the service's `--read-accounts` logins under `digit_read.ACCOUNTS_DIR`. Both are imported only when called (they need
OpenCV).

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
           "validate_config", "TASK", "locator", "service_module", "ROW", "LABEL", "readout"]

ROW = "perception.locate.digit"
TASK = "arrange_largest_number"
LABEL = "digit values"  # the readout's label on the arrange service (arrange_locate_service.VALUES_LABEL), asked with judge
service_module = "oeh_policy.perception.arrange_locate_service"  # serves the readout; the arrange row owns the file


def locator():
    """The digit reader (`digit_locate.DigitReader`): every digit-coloured region on the table fitted to the glyph outlines, face
    up and down, and the pads as discs. The arrange locator holds one as its `reader`; the readout letters its fits."""
    from .digit_locate import DigitReader
    return DigitReader


def readout():
    """The readout (`digit_read`): `lettered(locator, image)` letters the fits on the head image, and `read(shapes, path,
    accounts, table_z)` asks the model (a read-only `codex exec` session per read, up to three reads) which digit each letter
    marks."""
    from . import digit_read
    return digit_read


def enabled(cfg) -> bool:
    """The row is composed: `plugins.composed` names it (a `disabled` row is not composed)."""
    return task_row_enabled(cfg, ROW)


def validate_config(cfg):
    """No config of its own (the socket is the flat `review.rescue_skills.locate` block of the row `perception.locate`)."""
    check_task_row(cfg, ROW)
