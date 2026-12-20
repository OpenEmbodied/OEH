"""D9 committed snapshots are distinct from legacy time-relative queries."""
import asyncio
import copy
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from oeh_policy.memory.episode_memory import EpisodeMemory
from oeh_policy.memory.facade import MemoryFacade
from oeh_policy.memory.spatial_service import SpatialMemoryService, memory_operation
from oeh_policy.stmem_runtime import SpatialWorkerClient
from test_perception_memory_boundary import observed
from test_task_tree import tree, prepare, update


def files(directory):
    return {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


def client_for(service):
    client = SpatialWorkerClient.__new__(SpatialWorkerClient)
    client.memory_service = service
    client.failed = True
    client.last_context = {'sentinel': {'unchanged': True}}
    client.request = AsyncMock(side_effect=AssertionError('snapshot must not infer'))
    return client


def annotation(service, update_id='annotation'):
    entity = next(iter(service.memory.entities.values()))
    return {'update_id': update_id, 'annotations': [{'entity_id': entity['entity_id'],
        'observation_id': entity['state']['evidence'], 'label': 'block',
        'description': 'Evidence-bound description.', 'completeness': 'complete'}]}


@pytest.mark.asyncio
async def test_repeated_reads_are_detached_and_do_not_touch_backend_or_files(tmp_path, monkeypatch):
    _, service, _, _ = observed(tmp_path)
    client = client_for(service)
    api = MemoryFacade(spatial=client)
    first = await api.read_snapshot('stmem')
    before = files(tmp_path)
    entities = copy.deepcopy(service.memory.entities)
    sample = service.memory.sample_index
    cache = copy.deepcopy(client.last_context)
    for name in ('context', 'query', 'update'):
        monkeypatch.setattr(service.memory, name, Mock(side_effect=AssertionError('read-only')))
    for _ in range(3):
        assert await api.read_snapshot('stmem') == first
    altered = await api.read_snapshot('stmem')
    altered['snapshot']['entities'][0]['box']['center'] = ['tampered']
    altered['availability']['status'] = 'tampered'
    assert await api.read_snapshot('stmem') == first
    assert files(tmp_path) == before
    assert service.memory.entities == entities and service.memory.sample_index == sample
    assert client.last_context == cache
    assert first['snapshot']['snapshot_time'] == 0.
    assert first['snapshot']['entities'][0]['time'] == 0.
    assert first['perception'] == 'unavailable'
    client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_query_refresh_does_not_publish_snapshot(tmp_path):
    _, service, _, _ = observed(tmp_path)
    client = client_for(service)
    api = MemoryFacade(spatial=client)
    initial = await api.read_snapshot('stmem')
    result = await api.query('stmem', {'kind': 'memory_query', 'operation': 'snapshot'}, now=9.)
    assert result['spatial_context']['snapshot_time'] == 9.
    assert client.last_context['snapshot_time'] == 9.
    assert await api.read_snapshot('stmem') == initial


def test_annotation_and_working_set_publish_without_refreshing_geometry_time(tmp_path):
    _, service, _, _ = observed(tmp_path)
    initial = service.read_snapshot()['snapshot']
    value = annotation(service)
    service.update(value, 7., 'call')
    annotated = service.read_snapshot()['snapshot']
    assert annotated['snapshot_time'] == initial['snapshot_time'] == 0.
    entity = annotated['entities'][0]
    assert entity['description'] == 'Evidence-bound description.'
    assert entity['description_source']['known_at'] == 7.
    assert entity['description_source']['observed_at'] == entity['time'] == 0.
    assert entity['box'] == initial['entities'][0]['box']
    service.set_working_set({'phase': 'look', 'entity_ids': [], 'reason': 'fixture'}, 8., 'obs')
    working = service.read_snapshot()
    assert working['snapshot']['working_set']['time'] == 8.
    assert working['snapshot']['snapshot_time'] == 0.
    service.update(value, 20., 'different-call')
    assert service.read_snapshot() == working  # Replay cannot republish fresh metadata.


def test_cached_batch_publishes_cadence_not_new_measurement(tmp_path):
    _, service, batch, _ = observed(tmp_path)
    initial = service.read_snapshot()['snapshot']
    service.observe({**batch, 'status': 'cached', 'time': 3., 'sample_index': 11})
    latest = service.read_snapshot()['snapshot']
    assert latest['snapshot_time'] == 3. and latest['sample_index'] == 11
    assert latest['entities'][0]['time'] == initial['entities'][0]['time'] == 0.
    assert latest['entities'][0]['bbox_observed_at'] == 0.


def test_failed_write_with_partial_live_mutation_retains_published_snapshot(tmp_path, monkeypatch):
    _, service, _, _ = observed(tmp_path)
    saved = service.read_snapshot()['snapshot']
    def fail(*args):
        service.memory.working_set = {'partial': True}
        raise OSError('simulated write failure')
    monkeypatch.setattr(service.memory, 'set_working_set', fail)
    with pytest.raises(OSError):
        service.set_working_set({}, 4., 'obs')
    result = service.read_snapshot()
    assert result['snapshot'] == saved
    assert result['availability'] == {'status': 'write_failed', 'error_type': 'OSError'}
    assert service.memory.working_set == {'partial': True}  # No invented rollback.


def test_publication_failure_is_not_misreported_as_write_rejection(tmp_path, monkeypatch):
    _, service, batch, _ = observed(tmp_path)
    saved = service.read_snapshot()['snapshot']
    monkeypatch.setattr(service.memory, 'context', Mock(side_effect=RuntimeError('projection failed')))
    with pytest.raises(RuntimeError):
        service.observe({**batch, 'status': 'cached', 'time': 2., 'sample_index': 8})
    result = service.read_snapshot()
    assert result['snapshot'] == saved and service.memory.sample_index == 8
    assert result['availability'] == {'status': 'publication_failed', 'error_type': 'RuntimeError'}


@pytest.mark.asyncio
async def test_read_waits_for_existing_service_write_lock(tmp_path, monkeypatch):
    import threading
    _, service, _, _ = observed(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = service.memory.set_working_set
    def held(*args):
        entered.set()
        assert release.wait(5.)
        return original(*args)
    monkeypatch.setattr(service.memory, 'set_working_set', held)
    writer = asyncio.create_task(memory_operation(service, 'set_working_set', {'phase': 'new'}, 1., 'obs'))
    assert await asyncio.to_thread(entered.wait, 5.)
    reader = asyncio.create_task(memory_operation(service, 'read_snapshot'))
    await asyncio.sleep(.02)
    assert not reader.done()
    release.set()
    await writer
    assert (await reader)['snapshot']['working_set']['phase'] == 'new'


@pytest.mark.asyncio
async def test_empty_and_missing_backends_never_initialize_or_infer(tmp_path):
    api = MemoryFacade()
    for module in ('stmem', 'semmem', 'task_desc', 'module_desc', 'state_registry', 'action_history'):
        assert await api.read_snapshot(module) == {'status': 'not_observed', 'snapshot': None,
                                                  'availability': {'status': 'unavailable'}}
    with pytest.raises(ValueError, match='unknown'):
        await api.read_snapshot('invented')
    with pytest.raises(TypeError):
        await api.read_snapshot('stmem', now=1.)
    service = SpatialMemoryService(tmp_path, {})
    assert service.read_snapshot()['snapshot'] is None
    service.set_working_set({'phase': 'before observation'}, 0., None)
    assert service.read_snapshot()['snapshot']['snapshot_time'] is None
    assert service.read_snapshot()['snapshot']['working_set']['time'] == 0.


@pytest.mark.asyncio
async def test_record_snapshots_are_latest_only_preserve_zero_and_restore(tmp_path, monkeypatch):
    episode = EpisodeMemory(tmp_path)
    api = MemoryFacade(episode=episode)
    assert await api.read_snapshot('state_registry') == {'status': 'not_observed', 'snapshot': None,
                                                       'availability': {'status': 'available'}}
    episode.observe({'instruction': 'goal', 'sim_time_s': 0., 'request_id': 'r0'}, {})
    episode.observe({'instruction': 'goal', 'sim_time_s': 2., 'request_id': 'r1'}, {})
    state = await api.read_snapshot('state_registry')
    assert state['snapshot']['sequence'] == 1 and state['snapshot']['time_s'] == 2.
    assert (await api.read_snapshot('task_desc'))['snapshot']['time_s'] == 0.
    episode.action_history.record('receipt', request_id='r1', outcome={'status': 'ok'})
    result = await api.read_snapshot('action_history')
    assert result['snapshot']['time_s'] is None and result['snapshot']['sequence'] == 0
    result['snapshot']['evidence']['outcome']['status'] = 'tampered'
    assert (await api.read_snapshot('action_history'))['snapshot']['evidence']['outcome']['status'] == 'ok'
    assert (await api.query('state_registry'))['total'] == 2  # History remains available.
    restored = MemoryFacade(episode=EpisodeMemory(tmp_path))
    assert await restored.read_snapshot('state_registry') == state
    before = files(tmp_path)
    monkeypatch.setattr(Path, 'read_text', Mock(side_effect=AssertionError('read must not load files')))
    assert 'ContextController assembles enabled action schemas' in (await api.read_snapshot('module_desc'))['snapshot']
    assert await api.read_snapshot('state_registry') == state
    assert files(tmp_path) == before


def test_failed_record_append_does_not_publish(tmp_path, monkeypatch):
    episode = EpisodeMemory(tmp_path)
    store = episode.action_history
    store.record('candidate', request_id='r', time_s=0.)
    saved = store.read_snapshot()
    monkeypatch.setattr(Path, 'open', Mock(side_effect=OSError('disk failed')))
    with pytest.raises(OSError):
        store.record('receipt', request_id='r', time_s=1.)
    assert store.read_snapshot()["snapshot"] == saved["snapshot"]
    assert store.read_snapshot()["status"] == saved["status"]
    assert store.read_snapshot()["availability"] == {"status": "write_failed",
        "error_type": "OSError", "commit_status": "not_committed"}


@pytest.mark.asyncio
async def test_tree_snapshots_follow_all_commit_paths_and_restore(tmp_path):
    semantic = tree(tmp_path)
    api = MemoryFacade(semantic=semantic)
    initial = await api.read_snapshot('semmem')
    assert initial['snapshot']['last_time_s'] == 0.
    update(semantic, prepare())
    prepared = await api.read_snapshot('semmem')
    assert prepared['snapshot']['revision'] == 1
    binding = {'node_id': semantic.current_id, 'revision': semantic.revision}
    semantic.record_attempt('attempt', binding, source={'sim_time_s': 1.}, action={'kind': 'action'})
    assert (await api.read_snapshot('semmem'))['snapshot']['attempts']['attempt']['status'] == 'result_unknown'
    semantic.record_result('attempt', {'actual': 'receipt'})
    assert (await api.read_snapshot('semmem'))['snapshot']['attempts']['attempt']['status'] == 'result_recorded'
    semantic.close_intervals(3.)
    closed = await api.read_snapshot('semmem')
    assert closed['snapshot']['episode_closed'] is True
    assert tree(tmp_path).read_snapshot() == {key: value for key, value in closed.items() if key != 'restored'}
    assert closed['restored'] is False
    closed['snapshot']['nodes'].clear()
    assert semantic.read_snapshot()['snapshot']['nodes']


def test_failed_tree_checkpoint_retains_snapshot(tmp_path, monkeypatch):
    semantic = tree(tmp_path)
    saved = semantic.read_snapshot()
    monkeypatch.setattr(Path, 'replace', Mock(side_effect=OSError('rename failed')))
    with pytest.raises(OSError):
        update(semantic, prepare())
    assert semantic.read_snapshot()["snapshot"] == saved["snapshot"]
    assert semantic.read_snapshot()["status"] == saved["status"]
    assert semantic.read_snapshot()["availability"] == {"status": "write_failed",
        "error_type": "OSError", "commit_status": "unknown"}
    assert semantic.revision == 0


@pytest.mark.parametrize('operation', ['annotation', 'working_set'])
def test_new_snapshot_projection_failure_preserves_successful_legacy_write(tmp_path, monkeypatch, operation):
    _, service, _, _ = observed(tmp_path)
    saved = service.read_snapshot()['snapshot']
    monkeypatch.setattr(service.memory, 'context', Mock(side_effect=RuntimeError('snapshot projection failed')))
    if operation == 'annotation':
        result = service.update(annotation(service), 4., 'call')
        assert result['items'][0]['status'] == 'stored'
        assert next(iter(service.memory.entities.values()))['description_record']['time'] == 4.
    else:
        result = service.set_working_set({'phase': 'committed'}, 4., 'obs')
        assert result['status'] == 'stored'
        assert service.memory.working_set['phase'] == 'committed'
    assert service.read_snapshot()['snapshot'] == saved
    assert service.read_snapshot()['availability']['status'] == 'publication_failed'


@pytest.mark.asyncio
async def test_perception_availability_is_independent_of_committed_snapshot(tmp_path):
    from types import SimpleNamespace
    _, service, _, _ = observed(tmp_path)
    client = client_for(service)
    saved = (await client.read_snapshot())['snapshot']
    client.failed = False
    client.process = None
    assert (await client.read_snapshot())['perception'] == 'unavailable'
    client.process = SimpleNamespace(returncode=None)
    assert (await client.read_snapshot())['perception'] == 'available'
    client.process.returncode = 1
    failed = await client.read_snapshot()
    assert failed['perception'] == 'unavailable' and failed['snapshot'] == saved
