import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).parents[3]
spec = importlib.util.spec_from_file_location('upstream', ROOT / 'experiments/review-stmem/upstream.py')
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)


def checkout(path, text):
    path.mkdir()
    (path / 'native.py').write_text(text)
    for args in [('init', '-q'), ('add', 'native.py'),
                 ('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.test', 'commit', '-qm', 'fixture')]:
        subprocess.run(['git', '-C', str(path), *args], check=True)
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def test_old_native_head_and_modified_bugfix_cannot_pass_preflight(tmp_path):
    rd, xpl = tmp_path / 'native', tmp_path / 'xpl'
    rh, xh = checkout(rd, 'latest render fence'), checkout(xpl, 'paired transport')
    manifest = tmp_path / 'assets.json'
    manifest.write_text(json.dumps({'schema':'oeh.eval.robodojo_assets.v1', 'revision':'old-assets', 'objects_sha256':'verified-manifest'}))
    snapshot = {'robodojo':{'commit':rh, 'files_sha256':{'native.py':hashlib.sha256((rd/'native.py').read_bytes()).hexdigest()}},
        'xpolicylab':{'commit':xh}, 'assets':{'reused_revision':'old-assets', 'latest_revision':'new-assets',
            'old_assets_subtrees':{'Assets/Object':'same-tree'}, 'latest_assets_subtrees':{'Assets/Object':'same-tree'}}}
    assert upstream.verify(rd, xpl, manifest, snapshot)['latest_assets_content_equivalent']
    old = copy.deepcopy(snapshot)
    old['robodojo']['commit'] = '0'*40
    with pytest.raises(ValueError, match='audited upstream'):
        upstream.verify(rd, xpl, manifest, old)
    (rd/'native.py').write_text('stale implementation, same Git HEAD')
    with pytest.raises(ValueError, match='source mismatch'):
        upstream.verify(rd, xpl, manifest, snapshot)


def test_latest_press_variants_use_one_verified_native_stack_and_keep_historical_panels():
    snapshot = json.loads(upstream.SNAPSHOT.read_text())
    configs = [yaml.safe_load((ROOT/f'python/oeh-eval/examples/matrix/rdmem-review-stmem-press-{p}-upstream-20261016-v2.yaml').read_text())
               for p in ['k4']]
    for cfg in configs:
        rd = cfg['benchmarks']['robodojo']
        assert rd['pins'] == {k:snapshot[k]['commit'] for k in ['robodojo','xpolicylab']}
        assert rd['root'].endswith('RoboDojo-09bd5f5')
        assert cfg['review'] == configs[0]['review']
        assert cfg['review']['teacher']['image_downsample_k'] == 4
    panel = json.loads((ROOT/'python/oeh-eval/examples/robodojo-memory-panel-v1.json').read_text())
    original = copy.deepcopy(panel)
    derived = upstream.revalidate_panel(panel, snapshot)
    assert derived['benchmarks']['robodojo']['cases'] == original['benchmarks']['robodojo']['cases']
    assert derived['benchmarks']['robodojo']['source']['commit'] == snapshot['robodojo']['commit']
    assert derived['benchmarks']['robodojo']['historical_selection_provenance']['source'] == original['benchmarks']['robodojo']['source']
