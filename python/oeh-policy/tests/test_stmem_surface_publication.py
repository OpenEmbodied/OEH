"""Valid measured geometry must survive unknown completeness and presentation/reset."""
import copy
import json
import numpy as np
import pytest

from oeh_policy.memory.stmem import SpatialMemory
from oeh_policy.context.stmem_events import SpatialEvents
from oeh_policy.memory.stmem_queries import query_memory
from test_stmem_first_entity import observation


def setup(tmp_path):
    memory = SpatialMemory(tmp_path, require_confirmation=True, foundation_only=True)
    first = observation()
    first['geometry_provenance'] = {'depth': 'fixture', 'calibration': 'same_sample'}
    eid = memory.update([first], 0)[0]
    return memory, eid, first


def test_unknown_completeness_keeps_surface_center_axes_and_extent(tmp_path):
    m, eid, first = setup(tmp_path)
    r = m.query('current', eid, now=0)
    assert r['box']['center'] == first['box']['center']
    assert r['box']['R'] == first['box']['R']
    assert r['box']['dimensions'] == first['box']['dimensions']
    assert r['box']['extent_kind'] == 'visible_surface'
    assert r['geometry_scope'] == 'observed_visible_surface'
    assert r['dimensions_observed_at'] == first['time']
    assert r['pose_status']['center'] == 'observed_surface_bbox_center'
    assert r['pose_status']['R'] == 'observed_box_axes_not_object_orientation'
    assert r['motion'] == 'unknown' and r['velocity_m_s'] is None
    assert r['last_complete'] is None
    assert m.entities[eid]['state']['box'] == first['box']
    assert m.query('initial', eid)['initial_anchor']['box']['center'] == first['box']['center']


def test_partial_tracking_updates_measurement_without_changing_complete_template(tmp_path):
    m, eid, first = setup(tmp_path)
    partial = observation(.1, x=.02)
    partial['completeness'] = 'partial'
    partial['bbox_2d'] = [42, 52, 60, 70]
    partial['box']['dimensions'] = [.04, .02, .01]
    assert m.update([partial], .1) == [eid]
    r = m.query('current', eid, now=.1)
    assert r['box']['center'] == partial['box']['center']
    assert r['box']['dimensions'] == partial['box']['dimensions']
    assert r['geometry_association'] == 'tentative_bbox'
    assert r['visibility'] == 'occluded' and r['last_complete'] is None
    assert m.entities[eid]['best_observation']['box'] == first['box']


def test_missing_or_stale_geometry_is_separately_dated_not_current(tmp_path):
    m, eid, first = setup(tmp_path)
    m.update([], .1, visibility={eid: 'out_of_view'})
    r = m.query('current', eid, now=.1)
    assert r['box']['center'] is None
    assert r['geometry_scope'] == 'current_geometry_unknown'
    assert r['last_observed_geometry']['box']['center'] == first['box']['center']
    assert r['last_observed_geometry']['observed_at'] == 0
    assert r['last_observed_geometry']['accuracy'].startswith('uncalibrated')


def test_existing_complete_track_and_motion_contract_are_preserved(tmp_path):
    m = SpatialMemory(tmp_path, require_confirmation=True, foundation_only=True)
    first = observation();first['completeness'] = 'complete'
    eid = m.update([first], 0)[0]
    second = observation(.1, x=.01);second['completeness'] = 'complete'
    m.update([second], .1)
    raw = copy.deepcopy(m.entities[eid]['state'])
    r = m.query('current', eid, now=.1)
    assert r['geometry_scope'] == 'complete_observation_existing_contract'
    assert r['box']['center'] == raw['box']['center']
    assert r['velocity_m_s'] == raw['velocity_m_s'] and r['motion'] == raw['motion']
    assert r['last_complete']['time'] == second['time']
    assert r['last_complete']['observation_id'] == m.entities[eid]['surface_observation']['observation_id']


def test_notification_query_and_restorable_snapshot_keep_same_geometry(tmp_path):
    m, eid, first = setup(tmp_path)
    snapshot = m.context(0)
    entity = snapshot['entities'][0]
    notice = SpatialEvents().notify(snapshot)['entities'][0]
    queried = query_memory(m, 'current', entity_id=eid, now=0, fields=['box','geometry_scope'])
    assert notice['box']['center'] == queried['box']['center'] == first['box']['center']
    assert notice['geometry_scope'] == queried['geometry_scope'] == 'observed_visible_surface'
    restored = json.loads(json.dumps(snapshot))['entities'][0]
    assert restored['box'] == entity['box']
    stream = SpatialEvents()
    assert stream.notify(snapshot)
    assert stream.notify(copy.deepcopy(snapshot)) is None


def test_reobserving_unchanged_surface_does_not_resend_entity_for_dimension_clock(tmp_path):
    m, eid, first = setup(tmp_path)
    stream = SpatialEvents()
    stream.notify(m.context(0))
    # A new observation is a real measurement in Memory, not a semantic change
    # in Context. Its timestamp alone must not expand every following turn.
    next_observation = copy.deepcopy(first);next_observation['time'] = .1
    m.update([next_observation], .1)
    assert stream.notify(m.context(.1)) # matched → tentative/occluded is a real change
    again = copy.deepcopy(first);again['time'] = .2
    m.update([again], .2)
    assert m.query('current', eid, now=.2)['dimensions_observed_at'] == .2
    assert stream.notify(m.context(.2)) is None
    moved = copy.deepcopy(first);moved['time'] = .3;moved['box']['center'][0] += .01
    m.update([moved], .3)
    notice = stream.notify(m.context(.3))['entities'][0]
    assert notice['dimensions_observed_at'] == .3 and notice['observed_at'] == .3


def test_field_deletion_cannot_leak_through_last_observed_geometry(tmp_path):
    m, eid, _ = setup(tmp_path)
    m.mark_field_deleted(eid, 'box.center', reason='fixture withdrawal', now=.1)
    r = m.query('current', eid, now=.2)
    assert r['box']['center'] == 'deleted'
    assert r['last_observed_geometry']['box']['center'] == 'deleted'


@pytest.mark.asyncio
async def test_actual_staged_reset_seed_keeps_measured_box_and_unknown_complete(tmp_path):
    from test_stage_reset_policy import setup as stage_setup, ready, control
    runtime, packet, client, brain = stage_setup(tmp_path)
    m = SpatialMemory(tmp_path / 'surface', require_confirmation=True, foundation_only=True)
    o = observation(packet['sim_time_s'])
    eid = m.update([o], o['time'])[0]
    runtime.stmem.committed_context = m.context(o['time'])
    controller, call_id = await ready(brain, packet)
    await controller.dispatch_actions(brain, control(packet), packet, call_id, {'count': 0}, 4)
    blocks = [json.loads(item['text']) for item in brain.conversation.items
              if item.get('type') == 'text' and item['text'].startswith('{')]
    spatial = next(item['stmem_current'] for item in blocks if 'stmem_current' in item)
    entity = next(item for item in spatial['entities'] if item['entity_id'] == eid)
    assert entity['box']['center'] == o['box']['center']
    assert entity['geometry_scope'] == 'observed_visible_surface'
    assert entity['last_complete'] is None
    await brain._call(packet)
    assert not runtime.context_recovery_pending


@pytest.mark.parametrize('field,value', [('center',[1,2]),('center',[1,2,3,4]),('dimensions',[.1,.2]),('center',[0,0,float('nan')])])
def test_invalid_metric_box_is_rejected_before_publication(tmp_path, field, value):
    m = SpatialMemory(tmp_path, require_confirmation=True, foundation_only=True)
    o = observation();o['box'][field] = value
    with pytest.raises(ValueError, match='invalid metric box'):
        m.update([o],0)
    assert not m.entities
