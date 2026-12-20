"""Changed entity current states only; SpatialMemory owns all history and metadata."""
import copy
from .input_context import rounded


class SpatialEvents:
    """Send only current states of entities whose public information changed.

    Frame ticks, worker status and model-selected working sets are local metadata.
    The stream never replays history or sends a full scene on an idle frame.
    """
    def __init__(self):
        self.states={}
        self.perception_state = None

    @staticmethod
    def state(e):
        fields=('entity_id','semantic_annotation','label','description','bbox_2d','image_size','frame_id',
                'position_uncertainty_m','orientation_ambiguous','visibility','motion',
                'velocity_m_s','angular_velocity_rad_s','lifecycle','pose_status','bbox_status',
                'instruction_mentioned','interactable','avoid_interaction',
                'geometry_scope','geometry_association','last_observed_geometry','pixel_geometry','detector_label_candidates')
        state={k:copy.deepcopy(e[k]) for k in fields if k in e}
        if isinstance(state.get('pixel_geometry'), dict):
            for key in ('observed_at', 'scene_frame_id'):
                state['pixel_geometry'].pop(key, None)
        provenance = e.get('geometry_provenance') or {}
        multiview = provenance.get('multiview')
        if isinstance(multiview, dict):
            state['geometry_quality'] = {k: copy.deepcopy(multiview[k]) for k in
                ('cameras', 'fusion', 'mask_supported_fraction', 'accuracy', 'uncertainty_m_is_tracking_heuristic')
                if k in multiview}
            state['geometry_quality']['depth'] = provenance.get('depth')
        box=e.get('box')
        if isinstance(box,dict):
            state['box']={k:copy.deepcopy(box[k]) for k in
                          ('center','R','dimensions','extent_kind','orientation_kind') if k in box}
        elif box is not None:
            state['box']=copy.deepcopy(box) # Preserve a literal deleted tombstone.
        return rounded(state)

    @staticmethod
    def tombstones(state,previous):
        for key,old in previous.items():
            if key not in state:state[key]='deleted'
            elif isinstance(state[key],dict) and isinstance(old,dict):
                SpatialEvents.tombstones(state[key],old)
        return state

    def notify(self,snapshot,working_set=None,frame_id=None):
        updated=[]
        for entity in snapshot.get('entities',[]):
            eid=entity['entity_id'];previous=self.states.get(eid)
            state=self.tombstones(self.state(entity),previous or {})
            if previous!=state:
                # Current timestamp accompanies an actual update, but a clock tick
                # alone never triggers an update or replays older measurements.
                current=copy.deepcopy(state)
                if 'pixel_geometry' in entity:current['pixel_geometry']=copy.deepcopy(entity['pixel_geometry'])
                if entity.get("evidence") is not None:current["evidence"]=entity["evidence"]
                if entity.get('time') is not None:current['observed_at']=entity['time']
                if 'dimensions_observed_at' in entity:current['dimensions_observed_at']=entity['dimensions_observed_at']
                updated.append(current)
            self.states[eid]=state
        # Partial/stale responses do not imply that omitted entities were deleted.
        result = {'entities': updated} if updated else {}
        quality = snapshot.get('perception')
        if isinstance(quality, dict):
            # A new timestamp alone does not repeat a diagnostic. Changed quality
            # is useful even when no object mask survives the depth filter.
            comparable = rounded({k: v for k, v in quality.items() if k not in ('capture_id', 'measurement_time')})
            if comparable != self.perception_state:
                result['perception'] = {**comparable, **{k: quality[k] for k in
                    ('capture_id', 'measurement_time') if k in quality}}
                self.perception_state = comparable
        return result or None


def validate_working_set(value,snapshot):
    if not isinstance(value,dict) or set(value)!={'phase','entity_ids','reason'}:
        raise ValueError('stmem_working_set requires phase, entity_ids, reason on every response')
    if not isinstance(value['phase'],str) or not value['phase'].strip() or len(value['phase'])>240 or not isinstance(value['reason'],str) or len(value['reason'])>800:
        raise ValueError('invalid working-set phase/reason')
    ids=value['entity_ids'];known={e['entity_id'] for e in snapshot.get('entities',[])}
    if not isinstance(ids,list) or any(not isinstance(i,str) for i in ids) or len(ids)>32 or len(set(ids))!=len(ids) or any(i not in known for i in ids):
        raise ValueError('working set must contain unique known entity IDs; use [] and query unresolved objects')
    return copy.deepcopy(value)
