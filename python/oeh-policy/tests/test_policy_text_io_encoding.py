"""Every text file oeh_policy reads or writes names its encoding.

The RoboTwin client process switches LC_CTYPE to "C" after startup (2026-09-25, on the pod), and the OEH RoboTwin
path runs in that process: a read that leaves its encoding to the locale decodes ASCII and fails on any non-ASCII
byte of a pinned file (OpenWAM's step_limits.yml has an em dash).
"""

import ast
from pathlib import Path
import unittest

import oeh_policy

PACKAGE = Path(oeh_policy.__file__).parent
BINARY_OWNERS = {"os", "io", "tarfile", "gzip", "zipfile", "Image"}  # PIL.Image.open reads bytes


def text_io_without_encoding(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or any(kw.arg == "encoding" for kw in node.keywords):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name == "open":
            if isinstance(func, ast.Attribute) and getattr(func.value, "id", None) in BINARY_OWNERS:
                continue
            position = 0 if isinstance(func, ast.Attribute) else 1
            mode = node.args[position].value if len(node.args) > position and isinstance(
                node.args[position], ast.Constant) else None
            mode = next((kw.value.value for kw in node.keywords if kw.arg == "mode"
                         and isinstance(kw.value, ast.Constant)), mode)
            if isinstance(mode, str) and "b" in mode:
                continue
        elif name not in ("read_text", "write_text"):
            continue
        found.append(f"{path.name}:{node.lineno} {name}")
    return found


class TextEncodingTest(unittest.TestCase):
    def test_no_text_io_leaves_its_encoding_to_the_locale(self):
        found = [item for path in sorted(PACKAGE.glob("*.py")) for item in text_io_without_encoding(path)]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
