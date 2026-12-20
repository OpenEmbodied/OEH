"""Runtime-owned spatial memory; perception produces evidence but never owns history.

This service deliberately has no model client or worker transport. Inference may
fail or stop while existing observations remain queryable and annotatable.
"""
from __future__ import annotations

import copy
import asyncio
import functools
import threading

import numpy as np
from PIL import Image

from .memory_time import seconds
from .stmem import SpatialMemory
from .stmem_tracking import MaskPropagation


def serialized(method):
    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded


async def memory_operation(service, method, *args, **kwargs):
    """Run storage/CPU work off-loop; never abandon an in-flight mutation.

    Cancellation is propagated only after the operation finishes. The caller must
    not interpret cancellation as rejection: an update may already be persisted,
    and its existing update_id supports safe replay. No hard storage deadline is
    invented here; the separate perception IPC retains its configured deadline.
    """
    task = asyncio.create_task(asyncio.to_thread(getattr(service, method), *args, **kwargs))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if not cancelled:
                raise
    if cancelled:
        # Retrieve any error so cancellation never leaves an unobserved task.
        if not task.cancelled():
            task.exception()
        raise asyncio.CancelledError
    return task.result()


class SpatialMemoryService:
    def __init__(self, directory, cfg):
        self._lock = threading.RLock()
        self.memory = SpatialMemory(directory, require_confirmation=True, foundation_only=True,
            observation_confidence_threshold=cfg.get('observation_confidence_threshold', .6))
        self.mask_propagation = MaskPropagation()
        self._snapshot = None
        self._last_batch_time = None
        self._availability = {"status": "available"}
        self._perception_summary = None

    @serialized
    def read_snapshot(self):
        """No context/query calls, clock, image export, or backend initialization."""
        return {"status": "ok" if self._snapshot is not None else "not_observed",
                "snapshot": copy.deepcopy(self._snapshot),
                "availability": copy.deepcopy(self._availability)}

    def _write_and_publish(self, operation, snapshot, *, publication_required=False):
        try:
            result = operation()
        except Exception as exc:
            self._availability = {"status": "write_failed", "error_type": type(exc).__name__}
            raise
        if snapshot is None:  # Idempotent annotation replay is not a new commit.
            return result
        try:
            candidate = copy.deepcopy(snapshot(result))
            candidate["sample_index"] = self.memory.sample_index
        except Exception as exc:
            # The underlying write may already be durable. Do not claim rollback.
            self._availability = {"status": "publication_failed", "error_type": type(exc).__name__}
            if publication_required:
                raise
            return result
        self._snapshot = candidate
        self._availability = {"status": "available"}
        return result

    def _semantic_snapshot(self, result):
        # Semantic/working-set writes are not new geometry observations.
        observed_at = self._snapshot["snapshot_time"] if self._snapshot is not None else None
        return self.context(observed_at)

    @serialized
    def perception_priors(self):
        """Detached geometry only, never mutable entities, semantics or task state."""
        return {eid: {'state': {'box': copy.deepcopy(entity['state']['box'])}}
                for eid, entity in self.memory.entities.items()}

    @serialized
    def observe(self, batch, *, instruction=None):
        result = self._write_and_publish(lambda: self._observe(batch, instruction=instruction),
                                         lambda result: self.context(batch["time"]), publication_required=True)
        context = copy.deepcopy(self._snapshot)
        context.pop("sample_index")
        return {**result, "context": context}

    def _observe(self, batch, *, instruction=None):
        self._validate_batch(batch)
        now, sample = batch['time'], batch['sample_index']
        if batch['status'] == 'ok':
            with Image.open(batch['processed_rgb_path']) as source:
                image = np.array(source.convert('RGB'))
        if instruction is not None:
            self.memory.set_instruction(instruction, now=now)
        if batch['status'] == 'cached':
            self.memory.sample_index = sample
            for entity in self.memory.entities.values():
                self.memory.archive(entity, None, now, [], reason='scheduled_skip')
        elif batch['status'] == 'geometry_unavailable':
            # A rejected measurement is neither a detection miss nor a new pose.
            # Keep entity geometry/evidence/lifecycle intact and record only the
            # sample's availability. The next valid batch can resume normally.
            self.memory.log('perception_geometry_unavailable', {
                'time':now, 'sample_index':sample, 'perception':batch['multiview_status']})
            self.memory.sample_index = sample
        elif batch['status'] == 'ok':
            camera = batch['camera']
            self.mask_propagation.predict(image, camera, now, sample, self.memory)
            observations = copy.deepcopy(batch['observations'])

            def reidentify(evidence):
                self.memory.log('identity_review_needed', {
                    'observation_id': evidence['observation'].get('observation_id'),
                    'candidate_entity_ids': [c['entity_id'] for c in evidence['candidates']],
                    'time': now, 'llm_call': False})
                return None

            ids = self.memory.update(observations, now, reidentify=reidentify,
                visibility=batch.get('visibility', {}), sample_index=sample)
            self.mask_propagation.accept(image, camera, observations, ids, sample, self.memory)
            for obs in observations:
                if isinstance(obs.get('instruction_label'), str) and obs['instruction_label']:
                    self.memory.resolve(obs['instruction_label'])
        else:
            raise ValueError('unsupported perception observation status')
        self._last_batch_time = now
        if batch['status'] in ('ok', 'geometry_unavailable'):
            self._perception_summary = copy.deepcopy(batch.get('multiview_status'))
        return batch

    def _validate_batch(self, batch):
        # Admission precedes instruction changes, tracking prediction and archives.
        # Cadence samples are not measurements, but still advance this batch clock.
        if not isinstance(batch, dict) or batch.get('schema') != 'oeh.perception.observation_batch.v1':
            raise ValueError('unsupported perception observation batch')
        if batch.get('status') not in ('ok', 'cached', 'geometry_unavailable'):
            raise ValueError('unsupported perception observation status')
        now = seconds(batch.get('time'))
        if now is None:
            raise ValueError('observation time required')
        if self._last_batch_time is not None and now < self._last_batch_time:
            raise ValueError('perception batch time cannot move backwards')
        sample = batch.get('sample_index')
        if type(sample) is not int or sample < 0 or sample <= self.memory.sample_index:
            raise ValueError('perception sample_index must strictly increase')
        if batch['status'] == 'geometry_unavailable':
            # The rejection's reason is the evidence's vocabulary (scene.memory_evidence); memory imports no perception module.
            from ..perception.memory_evidence_definition import GEOMETRY_UNAVAILABLE
            quality = batch.get('multiview_status')
            if (batch.get('observations') != [] or not isinstance(quality, dict)
                    or quality.get('status') != 'geometry_unavailable'
                    or quality.get('reason') != GEOMETRY_UNAVAILABLE
                    or quality.get('fresh_geometry') is not False
                    or quality.get('rgb_available') is not True
                    or quality.get('measurement_time') != now
                    or not isinstance(quality.get('capture_id'), str) or not quality['capture_id']):
                raise ValueError('invalid rejected-geometry batch')
        if batch['status'] == 'ok':
            if not isinstance(batch.get('processed_rgb_path'), str) or not batch['processed_rgb_path']:
                raise ValueError('processed RGB path required')
            observations = batch.get('observations')
            if not isinstance(observations, list):
                raise ValueError('perception observations must be a list')
            camera = batch.get('camera')
            if not isinstance(camera, str) or not camera:
                raise ValueError('perception camera required')
            self.memory.validate_observations(observations, now)
            for obs in observations:
                if type(obs.get('sample_index')) is not int or obs['sample_index'] != sample:
                    raise ValueError('observation sample_index differs from batch')
                if obs.get('camera') != camera:
                    raise ValueError('observation camera differs from batch')

    @serialized
    def context(self, now):
        result = self.memory.context(now)
        if self._perception_summary is not None:
            result['perception'] = copy.deepcopy(self._perception_summary)
        return result

    @serialized
    def update(self, value, now, call_id):
        from .stmem_updates import apply_update
        replay = (isinstance(value, dict) and isinstance(value.get("update_id"), str)
                  and value["update_id"] in getattr(self.memory, "primary_updates", {}))
        return self._write_and_publish(lambda: apply_update(self.memory, value, now, call_id),
                                       None if replay else self._semantic_snapshot)

    @serialized
    def set_working_set(self, value, now, observation_id):
        return self._write_and_publish(lambda: self.memory.set_working_set(value, now, observation_id),
                                       self._semantic_snapshot)

    @serialized
    def query(self, **query):
        from .stmem_queries import query_memory
        return query_memory(self.memory, **query)
