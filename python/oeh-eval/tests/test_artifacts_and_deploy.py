import importlib.util
from pathlib import Path
import subprocess,tarfile
import pytest
from oeh_eval.artifacts import results_root,artifact_path
spec=importlib.util.spec_from_file_location('source_snapshot',Path(__file__).parents[1]/'ops/source_snapshot.py');snapshot=importlib.util.module_from_spec(spec);spec.loader.exec_module(snapshot)

def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
def repo_at(root):
 root.mkdir();git(root,'init','-q');git(root,'config','user.email','test@local.invalid');git(root,'config','user.name','test');return root

def test_results_are_external_and_old_paths_resolve(tmp_path,monkeypatch):
 r=tmp_path/'repo';r.mkdir();out=tmp_path/'results';(r/'.oeh-results-root').write_text(str(out))
 monkeypatch.delenv('OEH_RESULTS_ROOT',raising=False)
 assert results_root(r)==out and artifact_path(r/'benchmark-results/run/a.json',r)==out/'raw/run/a.json'
 assert artifact_path(r/'experiments/weekly/W/001/data/a.json',r)==out/'historical/experiments/weekly/W/001/data/a.json'
 monkeypatch.setenv('OEH_RESULTS_ROOT',str(r/'bad'))
 with pytest.raises(ValueError):results_root(r)

def test_snapshot_retains_head_but_does_not_ship_old_result_history(tmp_path):
 r=repo_at(tmp_path/'repo');(r/'benchmark-results').mkdir();(r/'benchmark-results/raw.json').write_text('private old experiment payload')
 git(r,'add','.');git(r,'commit','-qm','old results');blob=git(r,'rev-parse','HEAD:benchmark-results/raw.json')
 with pytest.raises(ValueError):snapshot.build(r,tmp_path/'blocked.tar.gz')
 git(r,'rm','-qr','benchmark-results');(r/'code.py').write_text('print(1)');git(r,'add','.');git(r,'commit','-qm','source only')
 archive=tmp_path/'source.tar.gz';d=snapshot.build(r,archive);dest=tmp_path/'unpack';dest.mkdir()
 with tarfile.open(archive) as t:
  assert not any('benchmark-results' in n for n in t.getnames());t.extractall(dest,filter='data')
 assert git(dest,'rev-parse','HEAD')==git(r,'rev-parse','HEAD') and (dest/'.git/shallow').is_file()
 assert subprocess.run(['git','-C',str(dest),'cat-file','-e',blob],capture_output=True).returncode!=0
 assert git(dest,'remote')=='' and d['artifact_findings']==0
