"""scripts/plugin-gates/bench_norm.py: the G1-bench difference classifier, on small hand-made captures."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/plugin-gates/bench_norm.py"
spec = importlib.util.spec_from_file_location("bench_norm", SCRIPT)
bench_norm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_norm)

MODEL = "python/oeh-policy/oeh_policy/model.py"


def write(root: Path, relative: str, value) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value, sort_keys=True), encoding="utf-8")


def libero(model_hash: str) -> dict:
    record = {"name": "libero", "policy_code_hashes": {"model.py": model_hash}}
    record["configuration_sha256"] = bench_norm.digest(record)
    return record


def oeh(model_hash: str, tree: str = "/x/tree") -> dict:
    return {"name": "oeh", "identity_files": {f"{tree}/{MODEL}": model_hash, f"{tree}/python/other.py": "same"}}


class Captures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base, self.cand = Path(self.tmp.name, "base"), Path(self.tmp.name, "cand")
        for root in (self.base, self.cand):
            write(root, "results.json", {"t.one": {"outcome": "passed", "compiles": 1}})

    def both(self, relative, a, b):
        write(self.base, relative, a)
        write(self.cand, relative, b)

    def run_norm(self, changed=(MODEL,)):
        return bench_norm.classify(self.base, self.cand, list(changed))

    def build(self):
        """One of each kind: an OEH policy config (a), a LIBERO one (b), a case config and a lock that carry their hashes."""
        old_oeh, new_oeh = oeh("old"), oeh("new")
        old_lib, new_lib = libero("old"), libero("new")
        self.both("t.one/1/out/policy/oeh.json", old_oeh, new_oeh)
        self.both("t.one/1/out/policy/libero.json", old_lib, new_lib)
        sha = bench_norm.sha
        old_file = (self.base / "t.one/1/out/policy/oeh.json").read_bytes()
        new_file = (self.cand / "t.one/1/out/policy/oeh.json").read_bytes()
        self.both("t.one/1/out/configs/case.yaml", f"policy: {sha(old_file)}\nlib: {old_lib['configuration_sha256']}\n",
                  f"policy: {sha(new_file)}\nlib: {new_lib['configuration_sha256']}\n")
        lock = lambda case, stamp: {"case": case, "compiled_utc": stamp, "body_sha256": stamp,
                                    "compute_host": {"pod": {"recorded": stamp, "id": "p"}}}
        old_case = (self.base / "t.one/1/out/configs/case.yaml").read_bytes()
        new_case = (self.cand / "t.one/1/out/configs/case.yaml").read_bytes()
        self.both("t.one/1/out/matrix.lock.json", lock(sha(old_case), "t0"), lock(sha(new_case), "t1"))

    def test_digest_matches_the_policy_contract(self):
        sys.path.insert(0, str(ROOT / "python/oeh-policy"))
        try:
            from oeh_policy.contracts import digest
        finally:
            sys.path.pop(0)
        value = {"b": [1, 2.5, None], "a": {"x": "é"}}
        self.assertEqual(bench_norm.digest(value), digest(value))

    def test_every_difference_is_classified(self):
        self.build()
        result = self.run_norm()
        self.assertEqual(result["unexplained"], [])
        counts = result["counts"]
        self.assertEqual((counts["a"], counts["b"], counts["c_case"], counts["c_lock"]), (1, 1, 1, 1))
        self.assertEqual(result["keys"], {("identity_files", MODEL): 1, ("policy_code_hashes", MODEL): 1})
        self.assertEqual(report_verdict(result), "EXPLAINED")

    def test_identical_captures_have_nothing_to_explain(self):
        self.both("t.one/1/out/configs/case.yaml", "same\n", "same\n")
        result = self.run_norm(())
        self.assertEqual((result["counts"]["differing"], result["unexplained"]), (0, []))

    def test_a_digest_for_a_file_the_pr_did_not_change_is_unexplained(self):
        self.build()
        result = self.run_norm(["python/oeh-policy/oeh_policy/contracts.py"])
        self.assertTrue(result["unexplained"])
        self.assertEqual(report_verdict(result), "UNEXPLAINED")

    def test_a_change_beyond_the_digests_is_unexplained(self):
        self.build()
        changed = oeh("new")
        changed["name"] = "renamed"
        write(self.cand, "t.one/1/out/policy/oeh.json", changed)
        reasons = [why for _, why in self.run_norm()["unexplained"]]
        self.assertIn("policy config differs beyond its source digests", reasons)

    def test_a_configuration_hash_that_is_not_the_records_digest_is_unexplained(self):
        self.build()
        forged = libero("new")
        forged["configuration_sha256"] = "0" * 64
        write(self.cand, "t.one/1/out/policy/libero.json", forged)
        reasons = [why for _, why in self.run_norm()["unexplained"]]
        self.assertTrue(any("not the digest of the record" in why for why in reasons))

    def test_a_derived_file_with_an_extra_difference_is_unexplained(self):
        self.build()
        write(self.cand, "t.one/1/out/configs/case.yaml", (self.cand / "t.one/1/out/configs/case.yaml").read_text() + "extra\n")
        paths = {str(path) for path, _ in self.run_norm()["unexplained"]}
        self.assertIn("t.one/1/out/configs/case.yaml", paths)

    def test_a_file_on_one_side_only_is_unexplained_but_a_test_on_one_side_is_skipped(self):
        self.build()
        write(self.cand, "t.one/1/out/configs/extra.yaml", "new\n")
        write(self.cand, "t.new/1/out/configs/x.yaml", "new test\n")
        result = self.run_norm()
        self.assertEqual([(str(p), w) for p, w in result["unexplained"]],
                         [("t.one/1/out/configs/extra.yaml", "file on one side only")])
        self.assertEqual(result["skipped_tests"], ["t.new"])

    def test_the_command_line_exit_codes(self):
        self.build()
        command = [sys.executable, str(SCRIPT), str(self.base), str(self.cand), "--changed"]
        self.assertEqual(subprocess.run(command + [MODEL], capture_output=True).returncode, 0)
        self.assertEqual(subprocess.run(command + ["python/other.py"], capture_output=True).returncode, 1)
        self.assertEqual(subprocess.run([sys.executable, str(SCRIPT), self.tmp.name, str(self.cand), "--changed", "x"],
                                        capture_output=True).returncode, 2)


def report_verdict(result) -> str:
    return bench_norm.report(result)[-1].rsplit(" ", 1)[-1]


if __name__ == "__main__":
    unittest.main()
