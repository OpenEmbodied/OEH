"""CPU compile/runner proof; no provider, native simulator or GPU calls."""
import json,sys
from pathlib import Path
from unittest.mock import patch
import pytest,yaml
from oeh_eval import matrix,campaign


def test_matrix_null_wall_compiles_through_frozen_policy(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_matrix import build_pod
    pod=build_pod(tmp_path)
    data=yaml.safe_load(pod['spec'].read_text());data['defaults']['wall_seconds']=None
    for name,block in data['benchmarks'].items():block['enabled']=name=='robodojo'
    data['conditions']=[x for x in data['conditions']if x['role']=='oeh_fast'];data['comparisons']=[]
    data['defaults']['compute']['concurrency']=3
    # The fixture's shared serving metadata may be augmented by compile; no service/model is started.
    pod['spec'].write_text(yaml.safe_dump(data,sort_keys=False))
    lock=matrix.compile_matrix(pod['spec'],tmp_path/'compiled',roots=pod['roots'],roles=['pilot'])
    assert not lock['warnings']
    for case in lock['cases']:
        cfg=json.loads(Path(case['config']).read_text());condition=next(iter(cfg['conditions'].values()));assert condition['budgets']['wall_seconds']is None
        policy=json.loads(Path(condition['configuration']['policy_config']).read_text());assert policy['wall_seconds']is None
        assert 'Infinity'not in json.dumps(cfg,allow_nan=False)


def test_campaign_passes_none_to_subprocess_wait_without_own_deadline(tmp_path):
    waits=[]
    class Process:
        def __init__(self,*a,**k):pass
        def wait(self,timeout=None):waits.append(timeout);return 0
    with patch('oeh_eval.campaign.subprocess.Popen',Process):
        code,failure,_=campaign._run_command(['fixture'],cwd=tmp_path,env={},timeout=None,log_path=tmp_path/'runner.log')
    assert code==0 and failure is None and waits==[None]


def test_null_wall_rejects_other_enabled_benchmarks_before_compile(tmp_path):
    example=Path(__file__).parents[1]/'examples/matrix/oeh-v1.yaml'
    data=yaml.safe_load(example.read_text());data['defaults']['wall_seconds']=None
    path=tmp_path/'mixed.yaml';path.write_text(yaml.safe_dump(data,sort_keys=False))
    with pytest.raises(matrix.CompileError,match='RoboDojo-only'):matrix.load_spec(path)
