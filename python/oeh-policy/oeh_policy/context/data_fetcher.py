"""Read-only per-call Memory access; no observation, inference, query exports or writes."""
import copy
from .memory_routes import memory_access


async def bind_decision(runtime, packet):
    """Context pins one committed spatial view before waking the model.

    This reads Memory without inference or writes. Only the active decision is
    retained here; the original packet/frame archive owns the historical record.
    """
    envelope = await memory_access(runtime).read_snapshot('stmem')
    observed = (envelope.get('snapshot') or {}).get('snapshot_time')
    if observed is not None and packet.get('sim_time_s') is not None and observed > packet['sim_time_s']:
        raise ValueError('Memory spatial snapshot is newer than the decision')
    runtime.context_decision_spatial = {'request_id': packet['request_id'], 'envelope': copy.deepcopy(envelope)}


class DataFetcher:
    def __init__(self, runtime):
        self.runtime = runtime
        self.bound_spatial = None

    async def fetch(self, request_id):
        api = memory_access(self.runtime)
        modules = {}
        for name in ('state_registry', 'task_desc', 'stmem', 'semmem', 'action_history'):
            modules[name] = await api.read_snapshot(name)
        state = modules['state_registry'].get('snapshot')
        if state is None:
            raise ValueError('context requires an observed Memory decision snapshot')
        if state.get('decision_snapshot_schema') != 'oeh.memory.decision.v1':
            raise ValueError('legacy Memory state snapshot requires a fresh observation')
        if state.get('request_id') != request_id:
            raise ValueError('Memory decision snapshot does not match requested decision')
        packet = copy.deepcopy(state['framework'])
        binding = self.bound_spatial
        if not binding or binding['request_id'] != request_id:
            binding = getattr(self.runtime, 'context_decision_spatial', None)
        spatial_envelope = modules['stmem']
        spatial = spatial_envelope.get('snapshot')
        observed_at = (spatial or {}).get('snapshot_time')
        future = observed_at is not None and packet.get('sim_time_s') is not None and observed_at > packet['sim_time_s']
        if binding and binding['request_id'] == request_id:
            pinned = binding['envelope']
            original = pinned.get('snapshot') or {}
            # Same-sample annotation/working-set revisions remain visible. New
            # geometry, even at an equal timestamp, belongs to another sample.
            advanced = ((spatial or {}).get('sample_index') != original.get('sample_index')
                        or observed_at != original.get('snapshot_time'))
            if future or advanced:
                modules['stmem'] = copy.deepcopy(pinned)
                for key in ('availability', 'perception'):
                    if key in spatial_envelope:
                        modules['stmem'][key] = copy.deepcopy(spatial_envelope[key])
                spatial = modules['stmem'].get('snapshot')
                observed_at = (spatial or {}).get('snapshot_time')
        if observed_at is not None and packet.get('sim_time_s') is not None and observed_at > packet['sim_time_s']:
            raise ValueError('Memory spatial snapshot is newer than the decision')
        self.bound_spatial = {'request_id': request_id, 'envelope': copy.deepcopy(modules['stmem'])}
        frame_ref = state.get('scene_frame_ref')
        scene = await self.fetch_scene_frame(api, frame_ref, packet)
        # Reject a request that changed while module/frame reads yielded.
        latest_state = (await api.read_snapshot('state_registry')).get('snapshot')
        if latest_state is None or latest_state.get('sequence') != state.get('sequence'):
            raise ValueError('Memory decision changed during context fetch')
        semantic = modules['semmem'].get('snapshot')
        result = {'packet': packet, 'machine_state': copy.deepcopy(state.get('machine_state')),
                  'spatial': copy.deepcopy(spatial) if spatial is not None else {'status': 'unavailable', 'entities': []},
                  'semantic': copy.deepcopy(semantic), 'semantic_restored': modules['semmem'].get('restored', False),
                  'task_background': copy.deepcopy((modules['task_desc'].get('snapshot') or {}).get('description', {})),
                  'scene_frame': scene, 'modules': {}}
        if scene is not None:
            modules['scene_frames'] = scene
        for name, envelope in modules.items():
            snapshot = envelope.get('snapshot') or {}
            result['modules'][name] = {'source': name, 'status': envelope['status'],
                'availability': copy.deepcopy(envelope.get('availability')),
                'perception': copy.deepcopy(envelope.get('perception')),
                'version': snapshot.get('revision', snapshot.get('sequence', snapshot.get('sample_index', snapshot.get('frame_id')))),
                'time_s': snapshot.get('time_s', snapshot.get('snapshot_time', snapshot.get('last_time_s', snapshot.get('sim_time'))))}
        return result

    async def fetch_scene_frame(self, api, frame_ref, packet):
        if not frame_ref:
            return await api.read_scene_frame(now=packet.get('sim_time_s'), metadata_only=True)
        scene = await api.read_scene_frame(frame_id=frame_ref['frame_id'], now=packet.get('sim_time_s'))
        if not scene or scene.get('snapshot') is None:
            raise ValueError('referenced Memory scene frame is unavailable at the decision time')
        return scene
