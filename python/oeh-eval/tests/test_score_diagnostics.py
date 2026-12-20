import json
from types import SimpleNamespace
from oeh_eval.score_diagnostics import instrument


def test_diagnostics_never_reexecute_stateful_predicates(tmp_path):
    class Manager:
        def __init__(self):
            self.check_list = [[("press", {"threshold": .5})]]
            self.query_list = [[[[], 3, 0]]]
            self.env = SimpleNamespace(success=[True])
            self.calls = 0
        def check_once(self, check, env_idx):
            self.calls += 1
            return False
        def step(self):
            self.check_once(self.check_list[0][0], 0)
            self.query_list[0][0][2] = 4
            self._mark_env_failed(0)
        def _mark_env_failed(self, env_idx):
            self.env.success[env_idx] = False
    instrument(Manager, tmp_path)
    manager = Manager(); manager.step()
    assert manager.calls == 1 and manager.env.success == [False]
    rows = [json.loads(s) for s in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert rows[0]["kind"] == "native_failed"
    assert rows[1]["evaluations"][0]["result"] is False
    assert rows[1]["queries"][0][0][2] == 4
