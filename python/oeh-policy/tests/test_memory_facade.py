"""Memory can be used without a Teacher, reply queue or model client."""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from oeh_policy.memory.episode_memory import EpisodeMemory
from oeh_policy.memory.facade import MemoryFacade
from oeh_policy.context.memory_routes import adjuncts
from test_task_tree import tree, SOURCE


@pytest.mark.asyncio
async def test_unified_reads_use_existing_stores_and_return_detached_results(tmp_path):
    episode = EpisodeMemory(tmp_path / 'episode')
    episode.observe({'instruction': 'goal', 'task_context': {'process': 'public'}, 'sim_time_s': 0.}, {})
    semantic = tree(tmp_path / 'semantic')
    saved = {'status': 'ok', 'spatial_context': {'entities': []}, '_image_items': [{'type': 'image'}]}
    spatial = SimpleNamespace(query=AsyncMock(return_value=saved))
    api = MemoryFacade(episode=episode, semantic=semantic, spatial=spatial)
    assert api.episode is episode and api.semantic is semantic and api.spatial is spatial
    assert (await api.query('task_desc'))['records'][0]['description']['instruction'] == 'goal'
    assert (await api.query('state_registry'))['total'] == 1
    assert (await api.query('action_history'))['total'] == 0
    assert 'ContextController assembles enabled action schemas' in await api.query('module_desc')
    assert 'In review-stmem return' not in await api.query('module_desc')
    result = await api.query('semmem', {'kind': 'task_tree_query', 'operation': 'full_tree', 'node_id': None})
    result['TaskTree'][0][0]['subgoal'] = 'changed by reader'
    assert semantic.state['nodes'][semantic.state['root_id']]['subgoal'] != 'changed by reader'
    result = await api.query('stmem', {'kind': 'memory_query', 'operation': 'snapshot'}, now=1.)
    result.pop('_image_items')
    result['spatial_context']['entities'].append({'entity_id': 'outside'})
    assert saved == {'status': 'ok', 'spatial_context': {'entities': []}, '_image_items': [{'type': 'image'}]}


@pytest.mark.asyncio
async def test_typed_updates_do_not_require_context_and_preserve_domain_checks(tmp_path):
    from test_task_tree import prepare
    semantic = tree(tmp_path)
    spatial = SimpleNamespace(update=AsyncMock(return_value={'status': 'stored'}))
    api = MemoryFacade(semantic=semantic, spatial=spatial)
    update = {'update_id': 'prepare', 'expected_revision': 0, 'operations': [prepare()]}
    original = copy.deepcopy(update)
    result = api.update_semantic(update, source=SOURCE)
    assert semantic.revision == 1 and update == original
    result.clear()
    with pytest.raises(ValueError):
        api.update_semantic({**update, 'update_id': 'stale'}, source=SOURCE)
    assert semantic.revision == 1
    assert await api.update_spatial({'update_id': 'annotation'}, now=1., call_id='independent-policy') == {'status': 'stored'}
    spatial.update.assert_awaited_once_with({'update_id': 'annotation'}, 1., 'independent-policy')


@pytest.mark.asyncio
@pytest.mark.parametrize('module', ['stmem', 'semmem', 'task_desc', 'unknown'])
async def test_missing_backend_never_enables_it_implicitly(module):
    with pytest.raises(ValueError):
        await MemoryFacade().query(module, {'kind': 'task_tree_query', 'operation': 'full_tree', 'node_id': None})


@pytest.mark.asyncio
async def test_only_context_formats_and_limits_reply_without_mutating_backend_result():
    raw = {'status': 'ok', 'text': 'x' * 25000, 'spatial_context': {'entities': []},
           '_image_items': [{'type': 'image'}]}
    spatial = SimpleNamespace(query=AsyncMock(return_value=raw))
    api = MemoryFacade(spatial=spatial)
    runtime = SimpleNamespace(memory_api=api, cfg={'stmem': {'max_query_calls': 4}}, emit=lambda *a: None)
    brain = SimpleNamespace(runtime=runtime)
    value = {'memory_query': [{'query_id': 'q', 'query': {'kind': 'memory_query', 'operation': 'snapshot'}}]}
    await adjuncts(brain, value, {'sim_time_s': 1.}, 'call')
    reply, images = brain.memory_replies[0]
    assert reply['memory_query_response']['result']['status'] == 'result_too_large' and images == []
    assert len((await api.query('stmem', value['memory_query'][0]['query'], now=1.))['text']) == 25000
    assert '_image_items' in raw and 'spatial_context' in raw


def test_memory_domain_modules_do_not_manage_brain_replies():
    import ast
    import oeh_policy.memory as memory
    for filename in ('facade.py', 'stmem_updates.py', 'task_tree_runtime.py'):
        syntax = ast.parse((Path(memory.__file__).parent / filename).read_text(encoding='utf-8'))
        assert not any(isinstance(node, ast.Attribute) and node.attr == 'memory_replies' for node in ast.walk(syntax))
