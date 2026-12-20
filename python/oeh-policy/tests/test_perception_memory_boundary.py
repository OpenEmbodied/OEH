"""Perception emits evidence; runtime-owned memory survives inference failure."""
import copy
import json
from unittest.mock import AsyncMock

import numpy as np
import pytest

from oeh_policy.memory.spatial_service import SpatialMemoryService
from oeh_policy.perception.stmem_perception import PerceptionWorker
from oeh_policy.stmem_runtime import SpatialWorkerClient


class Models:
    def infer(self, rgb, k, labels):
        mask = np.zeros(rgb.shape[:2], bool)
        mask[2:8, 2:8] = True
        return rgb, np.ones(rgb.shape[:2]), k, [{'mask': mask, 'label': 'block', 'confidence': .9}]


def observed(tmp_path):
    source = tmp_path / 'input.npz'
    np.savez(source, rgb=np.full((10, 10, 3), 100, np.uint8),
        K=[[100, 0, 5], [0, 100, 5], [0, 0, 1]], world_from_camera=np.eye(4))
    worker = PerceptionWorker({'labels': ['block']}, tmp_path / 'perception', Models())
    memory = SpatialMemoryService(tmp_path / 'memory', {})
    request = {'input': str(source), 'time': 0., 'frame_id': 'world', 'camera': 'cam_head'}
    batch = worker.process(request)
    result = memory.observe(batch)
    return worker, memory, batch, result


def test_worker_emits_json_evidence_without_memory_or_context(tmp_path):
    worker, memory, batch, result = observed(tmp_path)
    assert not hasattr(worker, 'memory') and not hasattr(worker, 'mask_propagation')
    assert not (tmp_path / 'perception' / 'memory').exists()
    assert 'context' not in batch and len(batch['observations']) == 1
    json.dumps(batch, allow_nan=False)
    # Existing calibrated visible-surface geometry is preserved exactly.
    obs = batch['observations'][0]
    assert np.allclose(obs['box']['center'], [-.005, -.005, 1.])
    assert obs['confidence'] == .9
    assert obs['geometry_provenance']['depth'] == 'DA3METRIC-LARGE'
    entity = next(iter(memory.memory.entities.values()))
    assert entity['state']['box'] == obs['box']
    assert len(result['context']['entities']) == 1
    for op in ('query', 'update', 'working_set', 'context'):
        with pytest.raises(ValueError, match='belong to memory'):
            worker.process({'operation': op})


def test_priors_are_detached_geometry_without_semantics(tmp_path):
    _, memory, _, _ = observed(tmp_path)
    eid = next(iter(memory.memory.entities))
    original = copy.deepcopy(memory.memory.entities[eid])
    priors = memory.perception_priors()
    assert set(priors[eid]) == {'state'} and set(priors[eid]['state']) == {'box'}
    priors[eid]['state']['box']['center'][0] = 999
    assert memory.memory.entities[eid] == original


@pytest.mark.asyncio
@pytest.mark.parametrize('through_facade', [False, True])
async def test_queries_updates_and_working_set_survive_worker_failure(tmp_path, through_facade):
    _, memory, _, result = observed(tmp_path)
    client = SpatialWorkerClient.__new__(SpatialWorkerClient)
    client.memory_service = memory
    client.last_context = result['context']
    client.failed = True
    client.process = None
    client.request = AsyncMock(side_effect=AssertionError('memory must not use inference transport'))
    eid = next(iter(memory.memory.entities))
    oid = memory.memory.entities[eid]['state']['evidence']
    update = {'update_id': 'primary:1', 'annotations': [{'entity_id': eid,
        'observation_id': oid, 'label': 'block', 'description': 'Observed textured block.',
        'completeness': 'complete'}]}
    arguments = {'kind': 'memory_query', 'operation': 'current', 'entity_id': eid}
    if through_facade:
        from oeh_policy.memory.facade import MemoryFacade
        api = MemoryFacade(spatial=client)
        result = await api.update_spatial(update, now=.1, call_id='main-call')
        query = await api.query('stmem', arguments, now=.1)
    else:
        result = await client.update(update, .1, 'main-call')
        query = await client.query(arguments, .1)
    assert result['items'][0]['status'] == 'stored'
    assert query.get('status') != 'memory_unavailable'
    assert query['spatial_context']['entities'][0]['description'] == 'Observed textured block.'
    working = await client.set_working_set({'phase': 'observe', 'entity_ids': [eid], 'reason': 'fixture'}, .1, oid)
    assert working['status'] == 'stored'
    client.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_observation_lock_spans_inference_and_memory_admission():
    import asyncio
    client = SpatialWorkerClient.__new__(SpatialWorkerClient)
    client.observation_lock = asyncio.Lock()
    entered, release = asyncio.Event(), asyncio.Event()
    order = []

    async def observation(now):
        order.append(('infer', now))
        if now == 0:
            entered.set()
            await release.wait()
        order.append(('admit', now))
        return now

    client._observe = observation
    first = asyncio.create_task(client.observe(0))
    await entered.wait()
    second = asyncio.create_task(client.observe(1))
    await asyncio.sleep(0)
    assert order == [('infer', 0)]
    release.set()
    assert await asyncio.gather(first, second) == [0, 1]
    assert order == [('infer', 0), ('admit', 0), ('infer', 1), ('admit', 1)]


def test_runtime_memory_preserves_legacy_export_layout(tmp_path):
    from types import SimpleNamespace
    import tarfile
    from oeh_eval.stmem_artifacts import export
    campaign = tmp_path / 'campaign'
    output = campaign / 'policy-runtime' / 'run' / 'case' / 'attempt' / 'review-stmem'
    output.mkdir(parents=True)
    calibration = tmp_path / 'calibration.json'
    calibration.write_text(json.dumps({'cam_head': {'source': 'observation',
        'frame_id': 'world', 'convention': 'opencv', 'units': 'm'}}))
    client = SpatialWorkerClient(SimpleNamespace(output=output,
        cfg={'stmem': {'camera': 'cam_head', 'calibration_file': str(calibration)}}))
    fixture = tmp_path / 'fixture'
    fixture.mkdir()
    _, _, batch, _ = observed(fixture)
    result = client.memory_service.observe(batch)
    eid = result['context']['entities'][0]['entity_id']
    legacy = output / 'stmem' / 'perception' / 'memory' / 'entities' / eid
    assert (legacy / 'entity.json').is_file()
    archive = tmp_path / 'objects.tar.gz'
    report = export(campaign, archive)
    assert report['entities'] == 1 and report['files'] > 1
    with tarfile.open(archive) as bundle:
        assert any(name.endswith('/' + eid + '/entity.json') for name in bundle.getnames())


@pytest.mark.asyncio
async def test_slow_memory_admission_keeps_loop_responsive_and_cancellation_serialized(tmp_path):
    import asyncio
    import threading
    from oeh_policy.memory.spatial_service import memory_operation
    _, _, batch, _ = observed(tmp_path)
    memory = SpatialMemoryService(tmp_path / 'slow-memory', {})
    entered, release = threading.Event(), threading.Event()
    original = memory.memory.update
    order = []

    def slow_update(*args, **kwargs):
        entered.set()
        assert release.wait(5), 'test did not release blocked admission'
        result = original(*args, **kwargs)
        order.append('admitted')
        return result

    memory.memory.update = slow_update
    admission = asyncio.create_task(memory_operation(memory, 'observe', batch))
    try:
        while not entered.is_set():
            await asyncio.sleep(.001)
        # If admission ran on the event loop this heartbeat could not progress.
        ticks = []
        for i in range(5):
            await asyncio.sleep(.001)
            ticks.append(i)
        assert len(ticks) == 5
        admission.cancel()
        query = asyncio.create_task(memory_operation(memory, 'context', 0.))
        await asyncio.sleep(.01)
        assert not admission.done() and not query.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await admission
        result = await query
        assert order == ['admitted'] and len(result['entities']) == 1
        # Cancelled await did not leave mutation running behind the caller.
        assert len(memory.memory.entities) == 1
    finally:
        release.set()
        if not admission.done():
            try:
                await admission
            except asyncio.CancelledError:
                pass


@pytest.mark.asyncio
async def test_local_query_validation_error_is_not_retryable_storage_failure(tmp_path):
    memory = SpatialMemoryService(tmp_path / 'memory', {})
    client = SpatialWorkerClient.__new__(SpatialWorkerClient)
    client.memory_service = memory
    result = await client.query({'operation': 'current', 'entity_id': 'missing'}, -1.)
    assert result['status'] == 'invalid_query'
    assert result['error_type'] == 'QueryInputError' and result['retryable'] is False
