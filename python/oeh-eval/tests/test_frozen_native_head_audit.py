"""Real Git-tree comparisons for a moving official dependency pointer."""
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3] / 'experiments/review-stmem'))
    import upstream
    root = tmp_path / 'native'
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), '-c', 'user.name=fixture',
                                       '-c', 'user.email=fixture@example.test', *args], text=True).strip()
    root.mkdir()
    git('init', '-q')
    (root / 'task.py').write_text('unchanged native task\n')
    git('add', 'task.py')
    git('update-index', '--add', '--cacheinfo', '160000,' + '1' * 40 + ',XPolicyLab')
    git('commit', '-qm', 'frozen native')
    base = git('rev-parse', 'HEAD')
    snapshot = {'robodojo': {'commit': base}, 'xpolicylab': {'commit': '1' * 40}}
    return upstream, root, git, snapshot


def test_pointer_only_change_keeps_both_frozen_implementations(native):
    api, root, git, snapshot = native
    git('update-index', '--cacheinfo', '160000,' + '2' * 40 + ',XPolicyLab')
    git('commit', '-qm', 'advance official pointer')
    result = api.audit_frozen_native(root, snapshot, git('rev-parse', 'HEAD'))
    assert result['status'] == 'native_tree_unchanged_frozen_dependency_retained'
    assert result['changed_paths'] == ['XPolicyLab']
    assert result['frozen_xpolicylab'] == '1' * 40
    assert result['official_xpolicylab'] == '2' * 40


def test_unlisted_native_change_is_still_rejected(native):
    api, root, git, snapshot = native
    (root / 'not_in_task_hash_list.py').write_text('native execution change\n')
    git('add', '.')
    git('commit', '-qm', 'change native implementation')
    with pytest.raises(ValueError, match='official native source changed'):
        api.audit_frozen_native(root, snapshot, git('rev-parse', 'HEAD'))


def test_dependency_pointer_cannot_be_replaced_with_a_regular_file(native):
    api, root, git, snapshot = native
    git('update-index', '--force-remove', 'XPolicyLab')
    (root / 'XPolicyLab').write_text('not a submodule\n')
    git('add', 'XPolicyLab')
    git('commit', '-qm', 'replace dependency type')
    with pytest.raises(ValueError, match='gitlink'):
        api.audit_frozen_native(root, snapshot, git('rev-parse', 'HEAD'))


def test_unchanged_head_needs_no_fetch(native):
    api, root, git, snapshot = native
    assert api.audit_frozen_native(root / 'missing', snapshot, snapshot['robodojo']['commit'])['status'] == 'same_head'
