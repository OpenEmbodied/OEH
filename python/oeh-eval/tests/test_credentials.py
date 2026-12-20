"""No credential reaches shared evaluation output: the scan names file, line and kind, and tables refuse such records.

A hybrid whose teacher calls a hosted model holds an API key. Sealed records are hashed and shared (tables, pulls
into Git, archives), so a key written into a runner log or a runtime report must stop them, and the report of it must
never repeat the key. Fake keys are assembled at run time, so this file holds no credential-shaped string itself.
"""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from oeh_eval.credentials import main, scan
from oeh_eval.tables import build_tables

from fixture_campaigns import build_case, ok

OPENAI = "sk-" + "proj-" + "Ab3" * 16
ANTHROPIC = "sk-" + "ant-" + "api03-" + "Zq9" * 12


class CredentialScanTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_a_key_is_found_by_line_and_kind_and_never_repeated(self):
        log = self.root / "attempts/a/runner.log"
        log.parent.mkdir(parents=True)
        log.write_text(f"start\nteacher ready\nPOST with key={OPENAI}\n", encoding="utf-8")
        (self.root / "attempts/a/events.jsonl").write_text(f'{{"auth": "{ANTHROPIC}"}}\n', encoding="utf-8")
        findings = scan([self.root])
        self.assertEqual(findings, [f"{self.root}/attempts/a/events.jsonl:1 Anthropic API key",
                                    f"{self.root}/attempts/a/runner.log:3 OpenAI API key"])
        self.assertFalse(any(OPENAI in item or ANTHROPIC in item for item in findings))
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main([str(self.root)]), 1)
        self.assertNotIn(OPENAI, out.getvalue() + err.getvalue())

    def test_media_binary_and_clean_text_pass(self):
        (self.root / "frame.png").write_bytes(b"\x89PNG" + OPENAI.encode())
        (self.root / "blob.dat").write_bytes(b"\0\1\2" + OPENAI.encode())
        (self.root / "notes.md").write_text("sk-learn is a library; tokens are counted, not stored\n", encoding="utf-8")
        self.assertEqual(scan([self.root]), [])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(self.root)]), 0)

    def test_tables_refuse_records_holding_a_credential_even_as_a_preview(self):
        case = build_case(self.root / "runs", "robodojo", "classify_objects", {"direct": ok(True)})
        stray = next(case.rglob("attempts/*")) / "teacher.log"
        stray.write_text(f"Authorization: Bearer {OPENAI}\n", encoding="utf-8")
        for validate in (True, False):
            expected = r"(?s)tables: credential-shaped strings .*teacher\.log:1 OpenAI API key"
            with self.subTest(validate=validate), self.assertRaisesRegex(ValueError, expected):
                build_tables([self.root / "runs"], validate=validate)


if __name__ == "__main__":
    unittest.main()
