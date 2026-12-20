"""A campaign directory runs under one identity: a resume under other evaluator code, another frozen file or an
edited config is refused before anything runs, and the refusal names what differs (review of eval/cli, P3).

The execution modules are frozen files of every adapter (robodojo.EXECUTION_MODULES), so merging an evaluator fix
into a line with running cases is exactly the "changed frozen file" case.
"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fixture_campaigns import ROLE_IDS, fake_benchmark, fake_config, ok

from oeh_eval.campaign import run_campaign

CAMPAIGN_PY = "/pod/oeh-eval/oeh_eval/campaign.py"
OUTCOMES = {"direct": ok(True), "oeh_fast": ok(False), "oeh_hybrid": ok(False)}


class CampaignIdentityTest(unittest.TestCase):
    def resume(self, first: dict, second: dict) -> tuple[str | None, list[str], list[str]]:
        """Run the direct condition under ``first``, then resume under ``second``: (refusal, attempts before,
        attempts after)."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "campaign"
            attempts = lambda: sorted(path.name for path in (output / "attempts").iterdir())
            with patch("oeh_eval.campaign._run_command", side_effect=fake_benchmark):
                run_campaign(fake_config(root, "robodojo", "classify_objects", OUTCOMES, **first), output,
                             conditions=[ROLE_IDS["direct"]])
                before = attempts()
                try:
                    run_campaign(fake_config(root, "robodojo", "classify_objects",
                                             second.pop("outcomes", OUTCOMES), **second), output)
                except ValueError as exc:
                    return str(exc), before, attempts()
                return None, before, attempts()

    def test_the_same_identity_resumes(self):
        refusal, before, after = self.resume({"frozen_files": {CAMPAIGN_PY: "a" * 64}},
                                             {"frozen_files": {CAMPAIGN_PY: "a" * 64}})
        self.assertIsNone(refusal)
        self.assertEqual((len(before), len(after)), (1, 3))  # direct reused, the other two run

    def test_an_evaluator_update_is_refused_before_anything_runs_and_names_the_file(self):
        refusal, before, after = self.resume({"frozen_files": {CAMPAIGN_PY: "a" * 64}},
                                             {"frozen_files": {CAMPAIGN_PY: "b" * 64}})
        self.assertTrue(refusal.startswith("campaign config changed; use a new output directory"))
        self.assertTrue(refusal.endswith(f": frozen.shared.files_sha256[{CAMPAIGN_PY}]"), refusal)
        self.assertEqual(before, after)  # nothing ran under the other code

    def test_an_edited_config_and_an_added_file_are_named_as_such(self):
        refusal, _, _ = self.resume({}, {"outcomes": dict(OUTCOMES, direct=ok(False)),
                                         "frozen_files": {CAMPAIGN_PY: "a" * 64}})
        differs = refusal.split(": ", 1)[1].split("; ")
        self.assertEqual(differs, ["config_sha256", "frozen.shared.config_sha256",
                                   "frozen.shared.files_sha256 (added)"])


if __name__ == "__main__":
    unittest.main()
