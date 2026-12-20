"""Every text file oeh_eval reads or writes names its encoding.

On the pod (2026-09-25) every RoboTwin attempt died at its first reset: something in the RoboTwin client process
switches LC_CTYPE to "C" after startup (the processes run with LANG=C.UTF-8, UTF-8 mode off), so a read without an
encoding decodes ASCII and OpenWAM's `benchmarks/robotwin/step_limits.yml` (an em dash in a comment) raised
UnicodeDecodeError in the evaluator's own runtime-config report. The official client read the file before the switch.
"""

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import oeh_eval

PACKAGE = Path(oeh_eval.__file__).parent
BINARY_OWNERS = {"os", "io", "tarfile", "gzip", "zipfile"}


def text_io_without_encoding(path: Path) -> list[str]:
    """open / Path.open / read_text / write_text calls in text mode that leave the encoding to the locale."""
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

    def test_step_limits_with_non_ascii_comments_read_under_a_c_locale(self):
        # The pod's condition, in a fresh process: LANG=C.UTF-8 (UTF-8 mode off), then LC_CTYPE switched to "C".
        script = ("import locale, sys; from pathlib import Path; locale.setlocale(locale.LC_CTYPE, 'C'); "
                  "from oeh_eval.robotwin_client import step_limit_override; "
                  "print(locale.getpreferredencoding(False), step_limit_override(Path(sys.argv[1]), 'stack_bowls_two'))")
        env = {key: value for key, value in os.environ.items() if not key.startswith("LC_")}
        env.update(LANG="C.UTF-8", PYTHONUTF8="0",
                   PYTHONPATH=os.pathsep.join([str(PACKAGE.parent), *filter(None, [env.get("PYTHONPATH")])]))
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "step_limits.yml").write_bytes(
                "# per-task limit: an estimate \u2014 not a ceiling\nstack_bowls_two: 800\n".encode())
            run = subprocess.run([sys.executable, "-c", script, str(Path(temp) / "eval_policy_wrapper.py")],
                                 env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        encoding, limit = run.stdout.split()
        self.assertNotIn("utf", encoding.lower())  # the child really decodes ASCII by default
        self.assertEqual(limit, "800")

if __name__ == "__main__":
    unittest.main()
