"""Synthetic utility compatibility only; no archived experiment replay."""
import copy
import pytest
from oeh_policy.context.offline_check import ArchivedSpatialMemory, ArchivedContextController
from oeh_policy.memory.facade import MemoryFacade
from oeh_policy.teacher import TeacherBrain
from test_task_tree_runtime import make_runtime, packet, RecordingClient
from test_context_image_tokens import IMAGE


@pytest.mark.asyncio
@pytest.mark.parametrize('api', ['openai_responses', 'codex_app_server'])
async def test_offline_queries_are_delivered_and_output_cannot_be_reused(tmp_path, api):
    import json
    from oeh_policy.context.offline_check import check_episode
    from test_task_tree_runtime import envelope, mutation
    from test_task_tree import prepare
    folder = tmp_path / 'archive' / 'episode' / 'review-stmem'
    packets = folder / 'teacher' / 'packets'
    packets.mkdir(parents=True)
    for index in (1, 2):
        current = {**packet(), 'request_id': f'r{index}', 'sim_time_s': float(index)}
        (packets / f'{index}.json').write_text(json.dumps(current))
        (folder / 'teacher' / f'call-{index:04d}.json').write_text(json.dumps({'packet_request_id': f'r{index}'}))
        value = envelope(execute=False, ops=mutation([prepare()]) if index == 1 else None,
            query=[{'query_id': 'tree', 'query': {'kind': 'task_tree_query', 'operation': 'full_tree', 'node_id': None}}])
        output = [{'type': 'function_call', 'call_id': f'c{index}', 'name': 'robodojo_execute', 'arguments': json.dumps(value)}]
        (folder / 'teacher' / f'call-{index:04d}-output.json').write_text(json.dumps({'output': output}))
    (folder / 'semmem').mkdir()
    (folder / 'semmem' / 'task-tree.json').write_text(json.dumps({'nodes': {'task-0': {'status': 'in_progress'}}}))
    target = tmp_path / 'output'
    result = await check_episode(folder, target, api=api)
    assert result['semantic_queries_replayed'] == 2
    assert result['semantic_updates_replayed'] == 1
    assert result['failures'] == [] and result['node_status_matches_original']
    delivered = json.loads((target / 'teacher' / 'call-0002.json').read_text())
    assert 'memory_query_response' in json.dumps(delivered['new_items'])
    assert result['partial_tree_deliveries'] == 2
    with pytest.raises(ValueError, match='fresh directory'):
        await check_episode(folder, target, api=api)


@pytest.mark.asyncio
async def test_archived_delivered_images_are_not_original_frame_manifests(tmp_path):
    runtime = make_runtime(tmp_path)
    archived = ArchivedSpatialMemory()
    archived.snapshot = {'entities': []}
    current = {**packet(), 'scene_frame': {'frame_id': 'historical-frame', 'sim_time': 1., 'images': []},
               'images': [{'artifact': 'derived.png', 'sha256': 'historical-hash'}]}
    archived.packet = copy.deepcopy(current)
    archived.images = [copy.deepcopy(IMAGE)]
    runtime.stmem = archived
    runtime.memory_api = MemoryFacade(episode=runtime.memory, spatial=archived)
    runtime.memory.observe(current, {})
    controller = ArchivedContextController(runtime)
    fetched = await controller.fetcher.fetch('r')
    assert fetched['scene_frame'] is None
    assert fetched['archived_delivered']['provenance'] == 'archived-delivered'
    assert controller._turn_packet(fetched)['scene_frame'] == current['scene_frame']
    assert controller._scene_images(fetched) == (archived.images, current['images'], [])
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    brain._context_controller = controller
    await controller.add_observation(brain, current, [])
    await brain._call(current)
    assert client.bodies
    assert not (tmp_path / 'teacher' / 'scene-images').exists()
