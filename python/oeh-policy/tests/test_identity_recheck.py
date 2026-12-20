"""scripts/decoupling/identity_recheck.py reproduces a runtime's configuration_sha256 from the record it leaves (gate 8), and
validate_config is idempotent on a validated configuration (gate 3) for the fixture configurations."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from oeh_policy.contracts import digest, encoded, validate_config
from test_review_mode import review_config

SCRIPT = Path(__file__).resolve().parents[3] / 'scripts' / 'decoupling' / 'identity_recheck.py'


def load_script():
    spec = importlib.util.spec_from_file_location('identity_recheck', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(directory, cfg):
    """What runtime.py writes: identity.json and configuration.json from the validated configuration."""
    directory.mkdir(parents=True)
    (directory / 'configuration.json').write_bytes(encoded(cfg))
    (directory / 'identity.json').write_bytes(encoded({'schema': 'oeh.policy.identity.v1', 'configuration_sha256': digest(cfg)}))


@pytest.fixture
def configurations(config, tmp_path):
    fast = validate_config(copy.deepcopy(config))
    review = validate_config(review_config(copy.deepcopy(config), tmp_path, 'http://127.0.0.1:9/v1'))
    composed = validate_config({**copy.deepcopy(review), 'plugins': {'rows': [{'id': 'truth.sim_probe', 'config': {'objects': ['cup']}}]}})
    return {'fast': fast, 'review': review, 'composed': composed}


def test_validate_config_is_idempotent_on_its_own_output(configurations):
    for name, cfg in configurations.items():
        assert digest(validate_config(json.loads(encoded(cfg)))) == digest(cfg), name


def test_the_script_reproduces_the_recorded_hashes_and_names_what_it_cannot(configurations, tmp_path, capsys):
    script = load_script()
    script.SKIP = ('/basetemp/',)  # pytest's own tmp_path is under pytest-of-*; keep the basetemp rule under test
    for name, cfg in configurations.items():
        record(tmp_path / 'runs' / name / 'review', cfg)
    record(tmp_path / 'runs' / 'basetemp' / 'x', configurations['fast'])  # a test temp dir: skipped
    tampered = tmp_path / 'runs' / 'tampered' / 'review'
    record(tampered, configurations['fast'])
    (tampered / 'configuration.json').write_bytes(encoded({**configurations['fast'], 'model_id': 'other'}))
    lonely = tmp_path / 'runs' / 'lonely'
    lonely.mkdir()
    (lonely / 'identity.json').write_bytes(encoded({'schema': 'oeh.policy.identity.v1', 'configuration_sha256': '0' * 64}))
    assert script.main(['x', str(tmp_path / 'runs')]) == 1
    out = capsys.readouterr().out
    assert 'BYTES ' in out and 'tampered' in out and 'NO-CONFIG ' in out and 'basetemp' not in out
    assert out.strip().endswith('reproduced 3/4 records (3 distinct hashes), 1 mismatched, 0 refused; 1 records without configuration.json skipped')
    (tampered / 'configuration.json').unlink()
    (tampered / 'identity.json').unlink()
    assert script.main(['x', str(tmp_path / 'runs')]) == 0
    assert capsys.readouterr().out.strip().endswith('reproduced 3/3 records (3 distinct hashes), 0 mismatched, 0 refused; 1 records without configuration.json skipped')
