"""Admission and semantic commit failures must not contaminate later snapshots."""
import copy
from pathlib import Path
from unittest.mock import Mock

import pytest

from test_memory_snapshots import annotation, files
from test_perception_memory_boundary import observed


def next_batch(batch, *, time=1., sample=1, status='ok'):
    result = copy.deepcopy(batch)
    result.update(time=time, sample_index=sample, status=status)
    for item in result['observations']:
        item.update(time=time, sample_index=sample)
    return result


@pytest.mark.parametrize('status', ['ok', 'cached'])
@pytest.mark.parametrize('time,sample', [(-1., 1), (float('nan'), 1), (float('inf'), 1),
    (None, 1), (True, 1), (1., -1), (1., 0), (1., 1.5), (1., True), (1., None)])
def test_invalid_envelope_has_no_admission_side_effects(tmp_path, monkeypatch, status, time, sample):
    _, service, batch, _ = observed(tmp_path)
    before_files = files(tmp_path)
    before_entities = copy.deepcopy(service.memory.entities)
    before_snapshot = service.read_snapshot()['snapshot']
    prediction = Mock(side_effect=AssertionError('must validate before tracking'))
    monkeypatch.setattr(service.mask_propagation, 'predict', prediction)
    with pytest.raises(ValueError):
        service.observe(next_batch(batch, time=time, sample=sample, status=status), instruction='changed')
    assert service.memory.instruction == ''
    assert service.memory.entities == before_entities
    assert service.memory.sample_index == 0 and service.memory.last_time_s == 0.
    assert service.read_snapshot()['snapshot'] == before_snapshot
    assert files(tmp_path) == before_files
    prediction.assert_not_called()


@pytest.mark.parametrize('defect', ['time', 'sample_index', 'camera', 'box', 'confidence'])
def test_invalid_evidence_is_rejected_before_instruction_or_tracking(tmp_path, monkeypatch, defect):
    _, service, batch, _ = observed(tmp_path)
    value = next_batch(batch)
    item = value['observations'][0]
    if defect == 'box':
        item['box']['dimensions'][0] = -1.
    elif defect == 'confidence':
        item['confidence'] = float('nan')
    else:
        item[defect] = {'time': .5, 'sample_index': 2, 'camera': 'different'}[defect]
    before = files(tmp_path)
    prediction = Mock(side_effect=AssertionError('must validate before tracking'))
    monkeypatch.setattr(service.mask_propagation, 'predict', prediction)
    with pytest.raises(ValueError):
        service.observe(value, instruction='changed')
    assert service.memory.instruction == ''
    assert files(tmp_path) == before
    prediction.assert_not_called()


def test_cached_cadence_tracks_batch_clock_without_refreshing_measurement(tmp_path):
    _, service, batch, _ = observed(tmp_path)
    service.observe(next_batch(batch, time=3., sample=10, status='cached'))
    saved = service.read_snapshot()['snapshot']
    assert saved['snapshot_time'] == 3. and saved['sample_index'] == 10
    assert saved['entities'][0]['time'] == 0. and service.memory.last_time_s == 0.
    before = files(tmp_path)
    for status in ('cached', 'ok'):
        with pytest.raises(ValueError, match='backwards'):
            service.observe(next_batch(batch, time=2., sample=11, status=status), instruction='changed')
    assert files(tmp_path) == before
    # Gaps are legal: the producer may consume indices on failed inference.
    service.observe(next_batch(batch, time=3., sample=15))
    assert service.memory.sample_index == 15 and service.memory.last_time_s == 3.


@pytest.mark.parametrize('failure', ['log', 'file'])
@pytest.mark.parametrize('later', ['empty_annotation', 'cached', 'fresh'])
def test_failed_working_set_does_not_leak_through_later_success(tmp_path, monkeypatch, failure, later):
    _, service, batch, _ = observed(tmp_path)
    saved = copy.deepcopy(service.memory.working_set)
    snapshot = service.read_snapshot()['snapshot']
    with monkeypatch.context() as patch:
        if failure == 'log':
            patch.setattr(service.memory, 'log', Mock(side_effect=OSError('log failed')))
        else:
            original = Path.write_text
            def fail_working(path, *args, **kwargs):
                if path.name == 'working-set.json':
                    raise OSError('file failed after log')
                return original(path, *args, **kwargs)
            patch.setattr(Path, 'write_text', fail_working)
        with pytest.raises(OSError):
            service.set_working_set({'phase': 'uncommitted'}, 1., 'observation')
    assert service.memory.working_set == saved
    assert service.read_snapshot()['snapshot'] == snapshot
    assert service.read_snapshot()['availability']['status'] == 'write_failed'
    if later == 'empty_annotation':
        service.update({'update_id': 'empty', 'annotations': []}, 2., 'call')
    else:
        service.observe(next_batch(batch, time=2., sample=2, status='cached' if later == 'cached' else 'ok'))
    assert service.read_snapshot()['snapshot']['working_set'] == saved
    assert service.read_snapshot()['availability']['status'] == 'available'
    # A later explicit retry can commit the desired semantics.
    service.set_working_set({'phase': 'committed'}, 3., 'observation')
    assert service.read_snapshot()['snapshot']['working_set']['phase'] == 'committed'


@pytest.mark.parametrize('failure', ['log', 'archive'])
@pytest.mark.parametrize('later', ['working_set', 'cached', 'fresh'])
def test_failed_annotation_does_not_leak_through_later_success(tmp_path, monkeypatch, failure, later):
    _, service, batch, _ = observed(tmp_path)
    saved = copy.deepcopy(service.memory.entities)
    value = annotation(service)
    with monkeypatch.context() as patch:
        patch.setattr(service.memory, 'log' if failure == 'log' else 'archive_summary',
                      Mock(side_effect=OSError('semantic persistence failed')))
        with pytest.raises(OSError):
            service.update(value, 1., 'call')
    assert service.memory.entities == saved
    assert value['update_id'] not in getattr(service.memory, 'primary_updates', {})
    if later == 'working_set':
        service.set_working_set({'phase': 'legitimate'}, 2., 'observation')
    else:
        service.observe(next_batch(batch, time=2., sample=2, status='cached' if later == 'cached' else 'ok'))
    assert service.read_snapshot()['snapshot']['entities'][0]['description'] == ''
    # Same update_id can retry, even if a log was written before archive failure.
    result = service.update(value, 3., 'retry')
    assert result['items'][0]['status'] == 'stored'
    assert service.read_snapshot()['snapshot']['entities'][0]['description'] == 'Evidence-bound description.'
    assert len(service.memory.entities[next(iter(saved))]['semantic_annotation_history']) == 1


def test_multi_annotation_failure_restores_all_touched_fields_and_cache(tmp_path, monkeypatch):
    _, service, _, _ = observed(tmp_path)
    entity = next(iter(service.memory.entities.values()))
    other = copy.deepcopy(entity)
    other['entity_id'] = 'second-entity'
    service.memory.entities[other['entity_id']] = other
    # Existing semantics, including context_label, must be restored, not cleared.
    service.update(annotation(service, 'committed'), .1, 'call')
    for item in service.memory.entities.values():
        item['context_label'] = 'old contextual label'
    value = annotation(service, 'fails-on-second')
    value['annotations'].append({**value['annotations'][0], 'entity_id': other['entity_id']})
    saved = copy.deepcopy(service.memory.entities)
    cache = copy.deepcopy(service.memory.primary_updates)
    original = service.memory.archive_summary
    count = 0
    def fail_second(item):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError('second entity archive failed')
        return original(item)
    with monkeypatch.context() as patch:
        patch.setattr(service.memory, 'archive_summary', fail_second)
        with pytest.raises(OSError):
            service.update(value, 1., 'call')
    assert service.memory.entities == saved
    assert service.memory.primary_updates == cache
    service.set_working_set({'phase': 'legitimate'}, 2., 'observation')
    entities = service.read_snapshot()['snapshot']['entities']
    assert all(item['label'] == 'old contextual label' for item in entities)
    assert service.update(value, 3., 'retry')['items'][1]['status'] == 'stored'


@pytest.mark.parametrize('path', [None, '', 'nonexistent.png'])
def test_missing_or_unreadable_image_does_not_mutate_instruction(tmp_path, monkeypatch, path):
    _, service, batch, _ = observed(tmp_path)
    value = next_batch(batch)
    if path is None:
        value.pop('processed_rgb_path')
    else:
        value['processed_rgb_path'] = path
    before = files(tmp_path)
    saved = copy.deepcopy(service.memory.entities)
    prediction = Mock(side_effect=AssertionError('must validate before tracking'))
    monkeypatch.setattr(service.mask_propagation, 'predict', prediction)
    with pytest.raises((ValueError, FileNotFoundError)):
        service.observe(value, instruction='changed')
    assert service.memory.instruction == '' and service.memory.entities == saved
    assert files(tmp_path) == before
    prediction.assert_not_called()
