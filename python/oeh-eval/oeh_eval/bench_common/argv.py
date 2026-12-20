"""`own options -- official arguments`: how every entry that wraps an official program splits its command line.

Moved unchanged from `oeh_eval.libero_official` (which re-exports it): the OpenWAM server entry, LIBERO's official loop
and RoboCasa GR1's client all use it.
"""

from __future__ import annotations

from typing import Sequence


def split_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """`own options -- official single_eval.py arguments`."""
    argv = list(argv)
    if "--" not in argv:
        raise ValueError("official single_eval.py arguments must follow --")
    cut = argv.index("--")
    return argv[:cut], argv[cut + 1:]
