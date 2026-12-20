import importlib.util
import json
from pathlib import Path
import pytest
from oeh_eval.matrix import load_spec,_panel_cases

ROOT=Path(__file__).parents[3]
sp=importlib.util.spec_from_file_location('sampling',ROOT/'experiments/review-stmem/sampling.py')
sampling=importlib.util.module_from_spec(sp);sp.loader.exec_module(sampling)


def test_layout_sampling_is_reproducible_frozen_and_uses_primary_population(tmp_path):
    template=ROOT/'python/oeh-eval/examples/matrix/rdmem-review-stmem-debug-swap_T-v1.yaml'
    a,sa=sampling.prepare(ROOT,template,tmp_path/'a',['swap_T'],7)
    b,sb=sampling.prepare(ROOT,template,tmp_path/'b',['swap_T'],7)
    assert sa==sb and 0<=sa['cases'][0]['layout_id']<50
    spec=load_spec(a);panel=json.loads(Path(spec['panel']).read_text());_panel_cases(panel,Path(spec['panel']))
    assert len(panel['benchmarks']['robodojo']['cases'])==1
    with pytest.raises(ValueError,match='already exists'):sampling.prepare(ROOT,template,tmp_path/'a',['swap_T'],8)
    selected=[]
    for seed in range(10):
        _,s=sampling.prepare(ROOT,template,tmp_path/f'x{seed}',['swap_T'],seed)
        selected.append(s['cases'][0]['layout_id'])
    assert len(set(selected))>1


@pytest.mark.parametrize('profile', ['v1', 'a40-v1'])
def test_local2x_hosts_use_the_same_random_frozen_layouts(tmp_path, monkeypatch, profile):
    module_spec = importlib.util.spec_from_file_location('local2x_campaign', ROOT / 'experiments/review-stmem/local2x/campaign.py')
    campaign = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(campaign)
    output = tmp_path / 'campaign'
    template = ROOT / f'python/oeh-eval/examples/matrix/rdmem-review-stmem-local2x-{profile}.yaml'
    monkeypatch.setenv('OEH_LAYOUT_SEED', '1234')
    calls = []

    def compile_fixture(argv, *, check):
        calls.append(argv)
        spec = load_spec(Path(argv[5]))
        panel = json.loads(Path(spec['panel']).read_text())
        selected = panel['benchmarks']['robodojo']['cases']
        output.mkdir()
        # Lock order need not match the two nodes' task order.
        (output / 'matrix.lock.json').write_text(json.dumps({'cases': list(reversed(selected))}))

    monkeypatch.setattr(campaign.subprocess, 'run', compile_fixture)
    campaign.compile_campaign(template, output)
    selection = json.loads((output / 'selection.json').read_text())
    expected = [item['case_id'] for item in selection['cases']]
    assert campaign.cases(output) == expected
    assert len(expected) == 6 and len(set(expected)) == 6
    assert all(0 <= item['layout_id'] < 50 for item in selection['cases'])
    assert set(expected) != set((ROOT / 'experiments/review-stmem/cases.txt').read_text().splitlines())
    monkeypatch.setenv('OEH_LAYOUT_SEED', '999')
    campaign.compile_campaign(template, output)
    assert campaign.cases(output) == expected and len(calls) == 1
    (output / 'matrix.lock.json').write_text(json.dumps({'cases': [{'case_id': expected[0]}] * 6}))
    with pytest.raises(ValueError, match='six distinct'):
        campaign.cases(output)
