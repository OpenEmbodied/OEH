"""Replay archived inputs through current Context, with no models or robot actions.

This is an offline validation utility, not a new Context storage/replay policy.
Original artifacts remain read-only; all new files go to --output.
"""
import argparse
import asyncio
import base64
import copy
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

from .context_controller import BaseContextController
from .data_fetcher import DataFetcher
from .memory_routes import task_update, adjuncts
from ..memory.episode_memory import EpisodeMemory
from ..memory.facade import MemoryFacade
from ..memory.task_tree_runtime import ensure_tree
from ..teacher import TeacherBrain


class ArchivedSpatialMemory:
    """Read-only adapter for snapshots already present in archived public packets."""
    def __init__(self):
        self.snapshot = None
        self.packet = {}
        self.images = []

    async def read_snapshot(self):
        return {'status': 'ok' if self.snapshot is not None else 'not_observed',
                'snapshot': copy.deepcopy(self.snapshot), 'provenance': 'archived-public-packet'}


class ArchivedDataFetcher(DataFetcher):
    async def fetch_scene_frame(self, api, frame_ref, packet):
        # Archive packet images are already delivered derivatives, NOT original
        # SceneFrames. Do not invent camera calibration, timestamps or manifests.
        return None

    async def fetch(self, request_id):
        value = await super().fetch(request_id)
        source = self.runtime.stmem
        if source.packet.get('request_id') != request_id:
            raise ValueError('archived delivered images do not match the decision')
        value['archived_delivered'] = {'provenance': 'archived-delivered',
            'scene_frame': copy.deepcopy(source.packet.get('scene_frame')),
            'metadata': copy.deepcopy(source.packet.get('images', [])),
            'images': copy.deepcopy(source.images)}
        return value


class ArchivedContextController(BaseContextController):
    """Utility-only image provider preserving the existing archive input format."""
    def __init__(self, runtime):
        super().__init__(runtime)
        self.fetcher = ArchivedDataFetcher(runtime)

    def _turn_packet(self, fetched):
        packet = super()._turn_packet(fetched)
        scene = fetched['archived_delivered']['scene_frame']
        if scene is not None:
            packet['scene_frame'] = copy.deepcopy(scene)
        return packet

    def _scene_images(self, fetched):
        archived = fetched['archived_delivered']
        return (copy.deepcopy(archived['images']), copy.deepcopy(archived['metadata']),
                copy.deepcopy((archived['scene_frame'] or {}).get('missing_images', [])))


class ArchivedClient:
    def __init__(self):
        self.closed = threading.Event()
        self.data = {}
        self.expected = []
        self.calls = 0
        self.image_occurrences = 0

    def create(self, body):
        def images(value):
            if isinstance(value, list):
                return [image for item in value for image in images(item)]
            if isinstance(value, dict):
                found = [value[key] for key in ('image_url', 'url') if key in value and isinstance(value[key], str)]
                return found + [image for item in value.values() for image in images(item)]
            return []
        urls = images(body)
        assert all(url.startswith('data:image/') for url in urls)
        assert all(url in urls for url in self.expected)
        self.image_occurrences += len(urls)
        self.calls += 1
        # Original usage is not reported as the cost of the new, unexecuted input.
        return copy.deepcopy(self.data), []


def packet_images(folder, packet):
    result = []
    for entry in packet.get('images', []):
        relative = entry.get('artifact')
        if not relative:
            raise ValueError('archived image has no artifact reference')
        candidates = [folder / 'stmem' / 'scene_frames' / relative, folder / 'teacher' / relative]
        path = next((path for path in candidates if path.is_file()), None)
        if path is None or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError('archived image is missing or outside the episode')
        data = path.read_bytes()
        if entry.get('sha256') and hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ValueError('archived image checksum mismatch')
        result.append({'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')})
    return result


async def check_episode(folder, output, *, api='openai_responses', teacher_settings=None, limits=None):
    if output.exists() and any(output.iterdir()):
        raise ValueError('offline output must be a fresh directory')
    output.mkdir(parents=True, exist_ok=True)
    packets = {p['request_id']: p for path in sorted((folder / 'teacher' / 'packets').glob('*.json'))
               for p in [json.loads(path.read_text(encoding='utf-8'))]}
    events = []
    runtime = SimpleNamespace(output=output, episode_id='offline-' + folder.parent.parent.name,
        cfg={'mode': 'review-stmem', 'stmem': {'max_query_calls': 4},
             'semmem': {'policy': 'hierarchical-policy', 'max_depth': 5},
             'review': {'teacher': {'api': api, 'model': 'offline-no-model', 'reasoning_effort': 'low'}}},
        contract=SimpleNamespace(benchmark='robodojo', review_cameras=('head', 'left', 'right')),
        method=SimpleNamespace(arms=('left', 'right'), gripper=True,
            limits={'student_max_steps': 20, 'correction_max_steps': 20, 'home_max_steps': 20}),
        review=SimpleNamespace(images=[]), stmem=ArchivedSpatialMemory(), task_tree=None,
        final_home_steps=0, closed=False, emit=lambda kind, payload: events.append((kind, payload)))
    runtime.cfg['review']['teacher'].update(copy.deepcopy(teacher_settings or {}))
    runtime.method.limits.update(limits or {})
    runtime.memory = EpisodeMemory(output / 'memory')
    runtime.memory_api = MemoryFacade(episode=runtime.memory, spatial=runtime.stmem)
    client = ArchivedClient()
    brain = TeacherBrain(runtime, client=client)
    brain._context_controller = ArchivedContextController(runtime)
    updates, context_losses, failures = 0, 0, []
    semantic_queries, omitted_spatial_queries, omitted_spatial_updates = 0, 0, 0
    discarded_semantic_queries = 0
    for call_path in sorted((folder / 'teacher').glob('call-*.json')):
        if call_path.name.endswith('-output.json'):
            continue
        call = json.loads(call_path.read_text(encoding='utf-8'))
        response_path = call_path.with_name(call_path.stem + '-output.json')
        if not response_path.exists():
            failures.append({'call': call_path.name, 'error': 'missing archived response'})
            continue
        response = json.loads(response_path.read_text(encoding='utf-8'))
        packet = copy.deepcopy(packets[call['packet_request_id']])
        # Drop the historical duplicate view; current Controller reconstructs it.
        packet.pop('semantic_context', None)
        runtime.memory.observe(packet, {})
        runtime.stmem.snapshot = copy.deepcopy(packet.get('spatial_context', {}))
        runtime.stmem.packet = copy.deepcopy(packet)
        runtime.stmem.images = packet_images(folder, packet)
        ensure_tree(runtime, packet)
        client.expected = [image['image_url'] for image in runtime.stmem.images]
        client.data = {'id': 'offline-' + call_path.stem, 'output': response.get('output', []),
                       'codex': response.get('codex', {})}
        await brain.context_controller.add_observation(brain, packet, runtime.stmem.images)
        answer = await brain._call(packet)
        if brain.context_controller.discard_response:
            context_losses += 1
            arguments = json.loads(answer.get('arguments', '{}')) if answer else {}
            discarded_semantic_queries += sum(q.get('query', {}).get('kind') == 'task_tree_query'
                for q in arguments.get('memory_query') or [])
            continue
        if answer:
            arguments = json.loads(answer.get('arguments', '{}'))
            if arguments.get('semmem_update') is not None:
                try:
                    task_update(brain, arguments, packet, answer.get('call_id', call_path.stem))
                    updates += 1
                except (ValueError, OSError) as exc:
                    failures.append({'call': call_path.name, 'error_type': type(exc).__name__, 'error': str(exc)})
                    continue  # Match the online dependent-operation failure boundary.
            queries = arguments.get('memory_query') or []
            task_queries = [q for q in queries if q.get('query', {}).get('kind') == 'task_tree_query']
            if task_queries:
                await adjuncts(brain, {'memory_query': task_queries}, packet, answer.get('call_id', call_path.stem))
                semantic_queries += len(task_queries)
            omitted_spatial_queries += len(queries) - len(task_queries)
            omitted_spatial_updates += int(arguments.get('memory_update') is not None)
        assert 'data:image/' not in json.dumps(brain.conversation.items)
    rows = [row for kind, row in events if kind == 'context_module_tokens']
    assert len(rows) == client.calls
    original = json.loads((folder / 'semmem' / 'task-tree.json').read_text(encoding="utf-8"))
    original_states = {nid: node['status'] for nid, node in original['nodes'].items()}
    current_states = {nid: node['status'] for nid, node in runtime.task_tree.state['nodes'].items()}
    query_failures = [row for kind, row in events if kind == 'primary_memory_query'
                      and row['result'].get('status') == 'query_failed']
    failures.extend({'error': 'semantic query failed', 'detail': row} for row in query_failures)
    return {'task': folder.parent.parent.name, 'transport': api, 'context_policy': 'base-policy',
            'semantic_policy': 'hierarchical-policy', 'packets': len(packets), 'archived_calls': client.calls,
            'semantic_updates_replayed': updates, 'discarded_context_loss_responses': context_losses,
            'semantic_queries_replayed': semantic_queries,
            'semantic_queries_discarded_with_context_loss': discarded_semantic_queries,
            'spatial_queries_not_replayed': omitted_spatial_queries,
            'spatial_updates_not_replayed': omitted_spatial_updates,
            'image_occurrences_materialized': client.image_occurrences,
            'unique_image_refs': len(brain.context_controller.image_refs.entries),
            'token_attribution_rounds': len(rows), 'node_status_matches_original': original_states == current_states,
            'tree_nodes': len(current_states),
            'tree_max_depth': max(node['depth'] for node in runtime.task_tree.state['nodes'].values()),
            'achieved_nodes': sum(status == 'achieved' for status in current_states.values()),
            'partial_tree_deliveries': sum(row.get('partial_tree', False) for kind, row in events if kind == 'task_tree_context'),
            'full_recovery_deliveries': sum(kind == 'context_recovery_delivered' for kind, row in events),
            'failures': failures, 'scope': 'archived inputs/semantic updates; no model or robot execution; historical clocks not re-certified'}


async def run(archive, output, *, api='openai_responses'):
    if output.resolve().is_relative_to(archive.resolve()):
        raise ValueError('output must be outside the original archive')
    results = []
    for folder in sorted(archive.glob('*/policy-runtime/robodojo/*/*/review-stmem')):
        results.append(await check_episode(folder, output / folder.parent.parent.name, api=api))
    if not results:
        raise ValueError('no archived episodes found')
    report = {'episodes': results, 'passed': all(not row['failures'] and row['node_status_matches_original'] for row in results)}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--api', choices=('openai_responses', 'codex_app_server'), default='openai_responses')
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(run(args.archive, args.output, api=args.api)) else 1)
