"""The time RoboDojo's official client gives one policy call is read from the pinned sources, not assumed.

RoboDojo ee67a14 builds XPolicyLab's WsModelClient without request_timeout_s, so XPolicyLab's 120 s default cuts
every call however long the adapter's deploy.yml allows (the slow-brain line lost 4 of 29 hybrid attempts to it
while compile checked the 900 s the adapters write). Compile must find the effective value or refuse.
"""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from oeh_eval.install import REQUEST_TIMEOUT_S
from oeh_eval.matrix_emit import CompileError
from oeh_eval.robodojo_emit import robodojo_request_timeout

from robodojo_client_fixture import CLIENT, EVAL_ENV, write_client_sources


class RoboDojoClientTimeoutTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.robo, self.xpl = root / "RoboDojo", root / "RoboDojo/XPolicyLab"
        self.read = []

        def read(path):
            self.read.append(Path(path).name)
            return Path(path).read_bytes()

        self.ctx = SimpleNamespace(block={"root": str(self.robo), "xpolicylab_root": str(self.xpl)},
                                   state=SimpleNamespace(read=read))

    def tearDown(self):
        self.temp.cleanup()

    def test_the_client_default_applies_when_the_official_env_passes_no_timeout(self):
        write_client_sources(self.robo, self.xpl)
        limit, source = robodojo_request_timeout(self.ctx)
        self.assertEqual(limit, 120.0)
        self.assertIn("passes no request_timeout_s", source)
        self.assertEqual(self.read, ["eval_env.py", "client.py"])  # both hashed into the compile's sources

    def test_the_client_default_is_read_not_assumed(self):
        write_client_sources(self.robo, self.xpl, client=CLIENT.replace("= 120.0", "= 45.0"))
        self.assertEqual(robodojo_request_timeout(self.ctx)[0], 45.0)

    def test_a_timeout_the_official_env_passes_makes_the_adapters_deploy_value_effective(self):
        passing = EVAL_ENV.replace("        ws_ping_timeout_s=",
                                   "        request_timeout_s=deploy_cfg.get(\"request_timeout_s\"),\n"
                                   "        ws_ping_timeout_s=")
        write_client_sources(self.robo, self.xpl, eval_env=passing)
        self.assertEqual(robodojo_request_timeout(self.ctx)[0], REQUEST_TIMEOUT_S)

    def test_an_unreadable_construction_is_refused(self):
        for label, eval_env, error in (
                ("kwargs", EVAL_ENV.replace("        url=url,", "        url=url,\n        **deploy_cfg,"),
                 "takes \\*\\*kwargs"),
                ("none", "# no policy client here\n", "expected one WsModelClient\\(\\.\\.\\.\\) call, found 0")):
            with self.subTest(label):
                write_client_sources(self.robo, self.xpl, eval_env=eval_env)
                with self.assertRaisesRegex(CompileError, error):
                    robodojo_request_timeout(self.ctx)


if __name__ == "__main__":
    unittest.main()
