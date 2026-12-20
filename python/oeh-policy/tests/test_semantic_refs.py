"""Versioned Context definitions preserve node identity and independent boundaries."""
import copy
import json
from types import SimpleNamespace

import pytest

from oeh_policy.context.semantic_refs import node_text, expand
from oeh_policy.context.retained_context import recent_interaction
from test_stage_reset_policy import setup, ready, control


def wire(conversation, value):
    return json.loads(node_text(conversation, json.dumps(value)))


def semantic(revision=7):
    node = {'node_id': 'leaf', 'kind': 'subgoal', 'subgoal': 'same words',
            'status': 'achieved', 'completion': {'verified': False, 'reason': 'primary claim'},
            'condition_status': 'counterevidenced', 'counterevidence_event_id': 'event',
            'repair_node_id': 'repair', 'resume_node_id': 'resume'}
    partial = {k: v for k, v in node.items() if k != 'completion'}
    return {'schema': 'oeh.semmem.event-tree.v6', 'revision': revision,
            'TaskTree': [[node, {**node, 'node_id': 'other'}]],
            'TaskQueues': [[{**node, 'queue_position': 1}]],
            'current_task': {**partial, 'is_current': True},
            'partial_tree': [[partial]]}


def test_exact_identity_revision_and_dynamic_positions_not_prose():
    c = SimpleNamespace()
    source = semantic()
    untouched = copy.deepcopy(source)
    first = wire(c, source)
    definitions = first['semantic_node_definitions']
    assert len(definitions) == 2
    assert first['TaskTree'][0][0]['semantic_node_ref'] == first['current_task']['semantic_node_ref']
    assert first['TaskTree'][0][1]['semantic_node_ref'] != first['current_task']['semantic_node_ref']
    resolved = expand(first, definitions)
    assert resolved['TaskQueues'][0][0]['queue_position'] == 1
    assert resolved['current_task']['is_current'] is True
    assert resolved['current_task']['completion']['verified'] is False
    assert resolved['current_task']['repair_node_id'] == 'repair'
    second = wire(c, source)
    assert 'semantic_node_definitions' not in second
    changed = wire(c, semantic(8))
    assert 'semantic_node_definitions' not in changed
    assert changed['revision'] == 8
    assert changed['TaskTree'] == first['TaskTree']
    assert source == untouched


def test_same_revision_conflict_never_overwrites_old_definition():
    c = SimpleNamespace()
    first = wire(c, semantic())
    before = copy.deepcopy(c._context_semantic_definitions)
    source = semantic()
    for row in source['TaskTree']:
        row[0]['status'] = 'pending'
    changed = wire(c, source)
    assert changed['TaskTree'][0][0] != first['TaskTree'][0][0]
    for ident, definition in before.items():
        assert c._context_semantic_definitions[ident] == definition
    resolved = expand(changed, c._context_semantic_definitions)
    assert resolved['TaskTree'][0][0]['status'] == 'pending'
    assert resolved['current_task']['status'] == 'achieved'


def test_historical_revision_scoped_and_unknown_not_relabeled():
    c = SimpleNamespace()
    old = semantic(2)
    source = {**semantic(9), 'query_result': old,
              'unknown': {'schema': 'oeh.semmem.query.v1', 'node': old['TaskTree'][0][0]}}
    result = wire(c, source)
    assert len(result['semantic_node_definitions']) == 2
    assert result['revision'] == 9 and result['query_result']['revision'] == 2
    assert result['unknown']['node'] == old['TaskTree'][0][0]
    recent = {'records': [{'kind': 'operation_returned', 'payload': {'result': result}}]}
    projected = recent_interaction(recent, node_definitions=c._context_semantic_definitions)
    assert 'semantic_node_ref' not in json.dumps(projected)
    assert projected['records'][0]['payload']['result']['query_result']['revision'] == 2
    fresh = SimpleNamespace()
    new = wire(fresh, projected)
    assert new['semantic_node_definitions']
    expand(new, new['semantic_node_definitions'])


def parse_items(items, prior=None):
    definitions = dict(prior or {})
    packets = []
    for item in items:
        if item.get('type') != 'text':
            continue
        try:
            value = json.loads(item['text'])
        except ValueError:
            continue
        definitions.update(value.get('semantic_node_definitions', {}))
        packets.append(expand(value, definitions))  # fails on any cross-boundary reference
    return definitions, packets


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
async def test_actual_first_ordinary_reset_and_same_thread_recovery(tmp_path, bounded, budget):
    runtime, p, client, brain = setup(tmp_path, bounded=bounded, budget=budget)
    c, cid = await ready(brain, p)
    definitions, packets = parse_items(client.bodies[0]['input'])
    assert definitions
    # Ordinary body remains self-contained and reuses the initial definition.
    second_defs, _ = parse_items(client.bodies[1]['input'], definitions)
    assert definitions.items() <= second_defs.items()
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    seed_defs, seed = parse_items(brain.conversation.items)
    assert seed_defs and any('historical_interaction' in v for v in seed)
    assert not hasattr(c, '_seed_plan_snapshot')
    await brain._call(p)  # confirm seed before probing a same-thread recovery
    before = len(brain.conversation.items)
    await c.prepare_turn(brain, p, pruned=True)
    recovered_defs, recovered = parse_items(brain.conversation.items[before:])
    assert recovered_defs and any('context_recovery' in v for v in recovered)


def test_current_plan_filter_precedes_definitions_and_keeps_counterevidence_links():
    from oeh_policy.context.reset_seed import current_plan
    source = semantic()
    retired = {'node_id': 'retired', 'kind': 'subgoal', 'subgoal': 'old failed plan', 'status': 'failed'}
    source['TaskTree'][0].append(retired)
    event = {'node_id': 'event', 'kind': 'event', 'event_type': 'completion_counterevidence',
             'completed_node_id': 'leaf', 'repair_node_id': 'repair', 'resume_node_id': 'resume',
             'evidence': {'observation_id': 'o-older', 'sim_time_s': 2., 'verified': False}}
    source['EventQueue'] = [event]
    snapshot = {'nodes': {'retired': retired, 'replan': {'event_type': 'failed_replan',
                         'failed_node_id': 'retired', 'removed_queue': ['retired']}}}
    c = SimpleNamespace()
    value = wire(c, current_plan(source, snapshot))
    assert all(d['node_id'] != 'retired' for d in value['semantic_node_definitions'].values())
    restored = expand(value, value['semantic_node_definitions'])
    assert restored['EventQueue'] == [event]
    assert restored['TaskTree'][0][0]['completion']['verified'] is False
    assert len(source['TaskTree'][0]) == 3


def test_absent_or_boolean_revision_stays_inline_and_binding_is_not_a_node():
    c = SimpleNamespace()
    for revision in (None, True):
        source = semantic(revision)
        source['task_binding'] = {'node_id': 'leaf', 'revision': 7}
        projected = wire(c, source)
        assert 'semantic_node_definitions' not in projected
        assert projected == source


def test_full_view_field_removal_is_new_version_but_partial_omission_reuses():
    c = SimpleNamespace()
    first = wire(c, semantic())
    old_ref = first['TaskTree'][0][0]['semantic_node_ref']
    partial = semantic()
    partial.pop('TaskTree'); partial.pop('TaskQueues')
    reused = wire(c, partial)
    assert reused['current_task']['semantic_node_ref'] == old_ref
    changed = semantic()
    for field in ('TaskTree', 'TaskQueues'):
        for row in changed[field]:
            for node in row:
                node.pop('completion', None)
    rewritten = wire(c, changed)
    assert rewritten['TaskTree'][0][0]['semantic_node_ref'] != old_ref
    assert 'completion' not in expand(rewritten, c._context_semantic_definitions)['TaskTree'][0][0]


def test_new_revision_partial_does_not_inherit_old_completion():
    c = SimpleNamespace()
    first = wire(c, semantic())
    newer = semantic(8)
    newer.pop('TaskTree'); newer.pop('TaskQueues')
    projected = wire(c, newer)
    resolved = expand(projected, c._context_semantic_definitions)
    assert 'completion' not in resolved['current_task']
    assert projected['current_task']['semantic_node_ref'] != first['current_task']['semantic_node_ref']
