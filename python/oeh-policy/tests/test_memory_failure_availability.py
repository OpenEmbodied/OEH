"""Archival failures remain visible without changing execution/domain outcomes."""
import copy
from pathlib import Path

import pytest

from oeh_policy.memory.records import RecordStore
from oeh_policy.memory.action_history import ActionHistory
from oeh_policy.memory.state_registry import StateRegistry
from oeh_policy.memory.task_desc import TaskDesc
from oeh_policy.memory.task_tree import EventTree


@pytest.mark.parametrize('kind', [RecordStore, ActionHistory, StateRegistry, TaskDesc])
def test_record_failure_preserves_evidence_and_success_resets_availability(tmp_path, kind):
    store = kind(tmp_path / 'records.jsonl')
    first = store.append({'outcome': {'status': 'ok'}}, time_s=0.)
    before = store.path.read_bytes()
    with pytest.raises(ValueError):
        store.append({'invalid': float('nan')}, time_s=1.)
    snapshot = store.read_snapshot()
    assert snapshot == {'status': 'ok', 'snapshot': first, 'availability': {
        'status': 'write_failed', 'error_type': 'ValueError', 'commit_status': 'not_committed'}}
    assert store.path.read_bytes() == before
    assert store.query()['records'] == [first]
    snapshot['availability'].clear()
    snapshot['snapshot']['outcome']['status'] = 'failed'
    assert store.read_snapshot()['availability']['status'] == 'write_failed'
    assert store.latest()['outcome']['status'] == 'ok'
    second = store.append({'outcome': {'status': 'ok'}}, time_s=2.)
    assert second['sequence'] == 1
    assert store.read_snapshot()['availability'] == {'status': 'available'}


def test_failure_before_first_observation_is_not_empty_success(tmp_path):
    store = RecordStore(tmp_path / 'records.jsonl')
    with pytest.raises(TypeError):
        store.append({'bad': object()})
    assert store.read_snapshot() == {'status': 'not_observed', 'snapshot': None,
        'availability': {'status': 'write_failed', 'error_type': 'TypeError',
                         'commit_status': 'not_committed'}}
    assert not store.path.exists()


@pytest.mark.parametrize('failure', ['partial_raise', 'short_write', 'close'])
def test_partial_or_close_failure_is_unknown_never_published(tmp_path, monkeypatch, failure):
    store = RecordStore(tmp_path / 'records.jsonl')
    saved = store.append({'stage': 'candidate'})
    original_open = Path.open

    class BrokenStream:
        def __enter__(self):
            self.stream = original_open(store.path, 'a', encoding='utf-8')
            return self

        def write(self, value):
            if failure == 'close':
                return self.stream.write(value)
            count = self.stream.write(value[:3])
            self.stream.flush()
            if failure == 'partial_raise':
                raise OSError('partial write')
            return count

        def __exit__(self, *args):
            self.stream.close()
            if failure == 'close':
                raise OSError('close failed')

    monkeypatch.setattr(Path, 'open', lambda *args, **kwargs: BrokenStream())
    with pytest.raises(OSError):
        store.append({'stage': 'receipt'})
    assert store.read_snapshot()['snapshot'] == saved
    assert store.query()['records'] == [saved]
    assert store.read_snapshot()['availability'] == {
        'status': 'write_failed', 'error_type': 'OSError', 'commit_status': 'unknown'}


def test_tree_failure_envelope_is_pure_and_recovers_on_success(tmp_path, monkeypatch):
    tree = EventTree(tmp_path, episode_id='episode', instruction='goal', start_time_s=0.)
    previous = tree.read_snapshot()['snapshot']
    candidate = copy.deepcopy(tree.state)
    candidate['revision'] += 1
    original_replace = Path.replace
    monkeypatch.setattr(Path, 'replace', lambda *args, **kwargs: (_ for _ in ()).throw(OSError('rename failed')))
    with pytest.raises(OSError):
        tree._commit(candidate)
    assert tree.read_snapshot()['snapshot'] == previous
    assert tree.read_snapshot()['availability']['commit_status'] == 'unknown'
    state = tree.read_snapshot()
    state['availability'].clear()
    assert tree.read_snapshot()['availability']['status'] == 'write_failed'
    monkeypatch.setattr(Path, 'replace', original_replace)
    tree._commit(candidate)
    assert tree.read_snapshot()['snapshot']['revision'] == previous['revision'] + 1
    assert tree.read_snapshot()['availability'] == {'status': 'available'}
