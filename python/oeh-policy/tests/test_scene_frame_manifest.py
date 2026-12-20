"""Current-frame fetch is read-only; image transformation belongs to Context."""
import copy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from oeh_policy.memory.stmem_frames import CAMERAS, SceneFrames
from oeh_policy.context.scene_images import materialize_scene_frame


def contents(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def scene(tmp_path):
    store = SceneFrames(tmp_path / 'memory' / 'scene_frames')
    vision = {camera: {'color': np.random.default_rng(i).integers(0, 256, (48, 64, 3), dtype=np.uint8)}
              for i, camera in enumerate(CAMERAS)}
    calibration = {camera: {'K': [[20., 0, 32.], [0, 20., 24.], [0, 0, 1]],
                             'frame_id': 'world', 'convention': 'opencv', 'units': 'm'}
                   for camera in CAMERAS}
    row = store.capture(vision, sim_time=.04, calibrations=calibration)
    store.link_entities(row['frame_id'], {'entities': [{'entity_id': 'e1', 'time': 0., 'evidence': 'observation-zero'}]})
    return store, row


def test_manifest_is_detached_and_reads_no_images_or_files(tmp_path, monkeypatch):
    store, row = scene(tmp_path)
    before = contents(tmp_path)
    snapshot = store.read_manifest(now=.04)
    with monkeypatch.context() as patch:
        patch.setattr(Image, 'open', Mock(side_effect=AssertionError('manifest cannot decode')))
        patch.setattr(Path, 'read_bytes', Mock(side_effect=AssertionError('manifest cannot read images')))
        patch.setattr(Path, 'read_text', Mock(side_effect=AssertionError('manifest cannot reload metadata')))
        patch.setattr(Path, 'write_bytes', Mock(side_effect=AssertionError('manifest cannot export')))
        patch.setattr(Path, 'write_text', Mock(side_effect=AssertionError('manifest cannot export')))
        assert store.read_manifest(frame_id=row['frame_id'], now=.04) == snapshot
    assert contents(tmp_path) == before
    changed = store.read_manifest()
    changed['snapshot']['cameras']['cam_head']['calibration']['K'][0][0] = 999
    changed['snapshot']['entity_state_refs'][0]['state_time'] = 100
    assert store.read_manifest() == snapshot
    assert snapshot['snapshot']['entity_state_refs'][0]['state_time'] == 0.


def test_manifest_never_returns_future_frame_or_refreshes_time(tmp_path):
    store, row = scene(tmp_path)
    assert store.read_manifest(now=0.)['snapshot'] is None
    future = store.capture({}, sim_time=.08)
    assert store.read_manifest(now=.04)['snapshot']['frame_id'] == row['frame_id']
    assert store.read_manifest(frame_id=future['frame_id'], now=.04)['snapshot'] is None
    assert store.read_manifest(now=3.)['snapshot']['sim_time'] == .08
    assert store.read_manifest(frame_id='unknown')['status'] == 'not_observed'
    for value in (-1., float('nan'), float('inf'), True):
        with pytest.raises(ValueError):
            store.read_manifest(now=value)


@pytest.mark.parametrize('k', [1, 4])
def test_context_materialization_matches_existing_query_pixels_and_metadata(tmp_path, k):
    store, row = scene(tmp_path)
    manifest = store.read_manifest(now=.04)
    before = contents(store.directory)
    result = materialize_scene_frame(manifest, output_directory=tmp_path / 'teacher' / 'scene-images', k=k)
    assert contents(store.directory) == before
    assert manifest == store.read_manifest(now=.04)
    expected = store.query(frame_ids=[row['frame_id']], k=k, limit=3, now=.04)
    assert result['_image_items'] == expected['_image_items']
    for actual, old in zip(result['images'], expected['images']):
        assert {k: v for k, v in actual.items() if k != 'artifact'} == {k: v for k, v in old.items() if k != 'artifact'}
        assert (tmp_path / 'teacher' / actual['artifact']).is_file()
        assert actual['original_sha256'] == row['cameras'][actual['camera']]['sha256']
    assert result['encoded_image_bytes'] == expected['encoded_image_bytes']
    assert result['next_offset'] == expected['next_offset']


def test_missing_images_are_explicit_without_substitution(tmp_path):
    store, row = scene(tmp_path)
    manifest = store.read_manifest()
    (store.directory / row['cameras']['cam_head']['artifact']).unlink()
    result = materialize_scene_frame(manifest, output_directory=tmp_path / 'teacher' / 'scene-images')
    assert len(result['images']) == 2
    assert result['missing_images'][0]['camera'] == 'cam_head'
    assert result['missing_images'][0]['sim_time'] == .04
    assert all(item['camera'] != 'cam_head' for item in result['images'])
    absent = materialize_scene_frame(store.read_manifest(now=0), output_directory=tmp_path / 'empty' / 'scene-images')
    assert absent['status'] == 'missing' and not absent['images']
    assert not (tmp_path / 'empty').exists()


@pytest.mark.parametrize('defect', ['checksum', 'outside_root', 'size'])
def test_corrupt_or_untrusted_references_fail_without_wrong_image(tmp_path, defect):
    store, _ = scene(tmp_path)
    manifest = store.read_manifest()
    source = manifest['snapshot']['cameras']['cam_head']
    if defect == 'checksum':
        source['sha256'] = '0' * 64
    elif defect == 'outside_root':
        source['artifact'] = '../../outside.png'
    else:
        source['size'] = [1, 1]
    with pytest.raises(ValueError):
        materialize_scene_frame(manifest, output_directory=tmp_path / 'teacher' / 'scene-images')
    assert not (tmp_path / 'teacher').exists()


def test_context_budget_failure_is_explicit(tmp_path):
    store, _ = scene(tmp_path)
    result = materialize_scene_frame(store.read_manifest(), output_directory=tmp_path / 'teacher' / 'scene-images',
                                     k=1, max_bytes=1024)
    assert result['status'] == 'image_exceeds_budget'
    assert result['next_offset'] == 0 and result['required_next_image_bytes'] > 1024
    assert not result['images'] and not (tmp_path / 'teacher').exists()


@pytest.mark.asyncio
async def test_worker_manifest_read_does_not_request_perception(tmp_path):
    from oeh_policy.stmem_runtime import SpatialWorkerClient
    store, _ = scene(tmp_path)
    client = SpatialWorkerClient.__new__(SpatialWorkerClient)
    client.scene_frames = store
    client.failed = True
    client.request = Mock(side_effect=AssertionError('manifest cannot request inference'))
    expected = store.read_manifest(now=.04)
    assert await client.read_scene_frame(now=.04) == expected
    client.request.assert_not_called()


def test_failed_archive_write_does_not_publish_frame_or_links(tmp_path, monkeypatch):
    store, row = scene(tmp_path)
    previous = store.read_manifest()
    original_open = Path.open
    def fail_index(path, *args, **kwargs):
        if path.name in {'frames.jsonl', 'entity-links.jsonl'}:
            raise OSError('archive unavailable')
        return original_open(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', fail_index)
        with pytest.raises(OSError):
            store.capture({}, sim_time=.08)
        assert store.read_manifest()['snapshot'] == previous['snapshot']
        assert store.read_manifest()['availability']['operations']['capture']['commit_status'] == 'unknown'
        with pytest.raises(OSError):
            store.link_entities(row['frame_id'], {'entities': []})
        assert store.read_manifest()['snapshot'] == previous['snapshot']
        assert store.read_manifest()['availability']['operations']['link_entities']['commit_status'] == 'unknown'
    # Files created before failure may remain; no global disk rollback is claimed.
    assert len(store.frames) == 1


def test_failure_availability_is_independent_per_operation(tmp_path, monkeypatch):
    store, row = scene(tmp_path)
    original_open = Path.open
    def fail_index(path, *args, **kwargs):
        if path.name == 'frames.jsonl':
            raise OSError('capture index failed')
        return original_open(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', fail_index)
        with pytest.raises(OSError):
            store.capture({}, sim_time=.08)
    store.link_entities(row['frame_id'], {'entities': []})
    result = store.read_manifest(metadata_only=True)
    assert result['snapshot'] is None and result['status'] == 'metadata_only'
    assert result['availability'] == {'status': 'write_failed', 'operations': {
        'capture': {'status': 'write_failed', 'error_type': 'OSError', 'commit_status': 'unknown'},
        'link_entities': {'status': 'available'}}}
    # A rejected attempt cannot retroactively resolve earlier uncertain I/O.
    with pytest.raises(ValueError):
        store.capture({}, sim_time=-1)
    assert store.read_manifest()['availability']['operations']['capture']['commit_status'] == 'unknown'
    store.capture({}, sim_time=.08)
    assert store.read_manifest()['availability']['status'] == 'available'
    # The inverse ordering must also preserve the independent link failure.
    with pytest.raises(KeyError):
        store.link_entities(row['frame_id'], {'entities': [{}]})
    store.capture({}, sim_time=.12)
    result = store.read_manifest()
    assert result['availability']['status'] == 'write_failed'
    assert result['availability']['operations']['link_entities'] == {
        'status': 'write_failed', 'error_type': 'KeyError', 'commit_status': 'not_committed'}
    result['availability']['operations']['capture']['status'] = 'tampered'
    assert store.read_manifest()['availability']['operations']['capture']['status'] == 'available'
    store.link_entities(row['frame_id'], {'entities': []})
    assert store.read_manifest()['availability']['status'] == 'available'


def test_empty_manifest_exposes_failure_without_read_side_effects(tmp_path, monkeypatch):
    store = SceneFrames(tmp_path / 'empty')
    with pytest.raises(ValueError):
        store.capture({}, sim_time=-1)
    before = contents(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'read_text', Mock(side_effect=AssertionError('read only')))
        patch.setattr(Path, 'write_text', Mock(side_effect=AssertionError('read only')))
        result = store.read_manifest(metadata_only=True)
    assert contents(tmp_path) == before and result['snapshot'] is None
    assert result['availability']['operations']['capture']['commit_status'] == 'not_committed'
