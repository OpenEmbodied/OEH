"""Publish measured surface boxes without asserting a complete rigid-object pose."""
import copy


def record_surface(entity, observation, *, association):
    entity['surface_observation'] = {
        'observed_at': observation['time'],
        'observation_id': observation['observation_id'],
        'camera': observation.get('camera'),
        'pixel_geometry': copy.deepcopy(observation.get('pixel_geometry')),
        **({'detector_label_candidates':copy.deepcopy(observation['detector_label_candidates'])}
           if 'detector_label_candidates' in observation else {}),
        'frame_id': observation['frame_id'],
        'box': {**copy.deepcopy(observation['box']),
                'extent_kind': 'visible_surface',
                'orientation_kind': 'box_axes_not_semantic_heading'},
        'association': association,
        'geometry_provenance': copy.deepcopy(observation.get('geometry_provenance')),
        'accuracy': 'uncalibrated_measurement_not_rigid_object_pose',
    }


def publish_surface(entity, state):
    """A fresh measured bbox has a center even if completeness is unknown.

    Old measurements remain separately dated; no prediction, semantic heading,
    object extent, velocity or unseen geometry is inferred from a surface fit.
    """
    record = entity.get('surface_observation')
    if record is None:
        return
    fresh = (state['age_s'] == 0 and state['time'] == record['observed_at']
             and state['visibility'] in {'visible', 'occluded'})
    complete = entity.get('last_complete') or {}
    if (fresh and complete.get('observation_id') == record['observation_id']
            and state['box'].get('center') is not None):
        # Do not replace an already admitted complete-observation track with a
        # raw surface fit, or erase its existing motion/alignment semantics.
        state['geometry_scope'] = 'complete_observation_existing_contract'
        return
    state['geometry_scope'] = 'observed_visible_surface' if fresh else 'current_geometry_unknown'
    state['motion'] = 'unknown'
    state['velocity_m_s'] = state['angular_velocity_rad_s'] = state['yaw_rad'] = None
    state.pop('predicted_center', None)
    state.pop('prediction_uncertainty_m', None)
    if fresh:
        state['box'] = copy.deepcopy(record['box'])
        state['geometry_provenance'] = copy.deepcopy(record['geometry_provenance'])
        state['geometry_observed_at'] = record['observed_at']
        state['dimensions_observed_at'] = record['observed_at']
        state['geometry_evidence'] = record['observation_id']
        state['geometry_association'] = record['association']
        state['pose_status'] = {'center': 'observed_surface_bbox_center',
                               'R': 'observed_box_axes_not_object_orientation',
                               'dimensions': 'observed_surface_extent'}
        state['observed_or_predicted'] = 'surface_measurement'
    else:
        historical = copy.deepcopy(record)
        # A withdrawn public field must not reappear through an alternate view.
        for field, status in entity.get('field_status', {}).items():
            if status['status'] == 'deleted' and field.startswith('box.'):
                historical['box'][field.split('.', 1)[1]] = 'deleted'
        state['last_observed_geometry'] = historical
